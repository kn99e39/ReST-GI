"""same_light.py GENERATOR.pt OUT.json: worklog 166: is the source state of LR3 with the lamp's light kept (the default now) an estimate of the same light as one that asks every point anew? The sofa at two places. The light asked anew
is the mean of N builds with other numbers (N = 6, 24, 96, seeds far apart); if the two ways estimate one light, what they differ by falls as N grows, down to the noise of the kept way itself (its own two halves).
One renderer at a time (three do not fit the card)."""
import json, sys
sys.path[:0] = ["C:/Projects/ReST-GI/experiments/coflo140c"]
from scene import *                                                     # noqa: F401,F403  (first)
import generators as G
s = Scene("lr3").compile(); s.place({}); model = G.load(sys.argv[1])[0].requires_grad_(False); rows = []
make = lambda **how: FirstHitRenderer(s.adapter, s.carrier, s.operators, s.spatial, model, (s.features, s.frame), clusters=True, reconstructor=None, **how)
gen = np.random.default_rng(166); seeds = gen.choice(1 << 20, 96, replace=False).tolist(); PLACES = (0., -.12)
def state(r, seed):
    m = r.points.add(r.adapter, r.states.incident(moments=True), seed, None if r.chains is None else r.chains.patches).moments.view(s.carrier.NP, -1, 5, 3).double().sum(3)
    return torch.cat((m[:, :, 0], m[:, :, 1:3].sum(1)), 1).cpu()        # [NP, NB + 2]: flux per bin; the sums of u and v times flux
got = {}
WAYS = [("anew", dict(sky=None), 96, 0), ("shared", {}, 12, 80), ("every point", {}, 12, 80)]
if os.environ.get("SAME_MORE"):                                           # .. with more builds of the kept way, and with the light that stands gathered over eight times as many passes
    WAYS = [WAYS[0], ("shared, 96 builds", {}, 96, 80), ("shared, 512 passes", dict(sky=dict(passes=512)), 12, 530)]
for way, how, many, warm in WAYS:
    s.place({}); r = make(**how)
    if way == "every point": r.points.step = np.ones_like(r.points.step)
    if way != "anew":
        for g, at in (("sofa", ([0, 0, -.01], 0.)), ("table", ([0, 0, 0], 2.))):                       # (they begin to move: the light past what stands is gathered without them)
            for k in range(warm): s.place({g: at}, mitsuba=False); r.update()
    for z in PLACES:
        s.place({"sofa": ([0, 0, z], 0.)}, mitsuba=False); r.update(); got[way, z] = torch.stack([state(r, k) for k in seeds[:many]])
    say(way, "done", "" if r.points.standing is None else f"| passes of the light that stands: {r.points.standing.count}"); del r; gc.collect(); torch.cuda.empty_cache()
off = lambda x, y, on: 100 * float((x - y)[on].norm() / x[on].norm().clamp_min(1e-30))
sofa = s.objects["sofa"].cpu(); moving = sofa | s.objects["table"].cpu()
flux = lambda x: x[..., :-2].sum(-1); bins = lambda x: x[..., :-2]; place = lambda x: x[..., -2:] / flux(x).clamp_min(1e-30)[..., None]
for z in PLACES:
    A = got["anew", z]; lit = flux(A.mean(0)) > 1e-4 * flux(A.mean(0)).max()
    for name, on in (("all", lit), ("what stands", lit & ~moving), ("the sofa", lit & sofa)):
        for way in [w[0] for w in WAYS[1:]]:
            X = got[way, z]; x = X.mean(0); h = len(X) // 2; e = dict(sofa=z, patches=name, count=int(on.sum()), way=way, builds=len(X), light=float(flux(x)[on].sum() / flux(A.mean(0))[on].sum()), own=off(flux(X[:h].mean(0)), flux(X[h:].mean(0)), on))
            for n in (6, 24, 96):
                a = A[:n].mean(0); e[f"patch_{n}"], e[f"bin_{n}"] = off(flux(a), flux(x), on), off(bins(a), bins(x), on)
                e[f"place_{n}"] = float((place(a) - place(x))[on].norm(dim=1).mean())
                e[f"patch_noise_{n}"] = off(flux(A[:n // 2].mean(0)), flux(A[n // 2:n].mean(0)), on) / 2       # (of the mean of n: half of what its two halves differ by)
            rows.append(e)
            say(f"sofa at {z}, {name} ({e['count']}), {way}: light {e['light']:.4f}; by patch against the mean of 6 / 24 / 96 anew: {e['patch_6']:.2f} / {e['patch_24']:.2f} / {e['patch_96']:.2f} % (noise of those means {e['patch_noise_6']:.2f} / {e['patch_noise_24']:.2f} / {e['patch_noise_96']:.2f} %; two halves of this way {e['own']:.2f} %); by bin {e['bin_6']:.2f} / {e['bin_24']:.2f} / {e['bin_96']:.2f} %; place {e['place_6']:.4f} / {e['place_24']:.4f} / {e['place_96']:.4f}")
json.dump(rows, open(sys.argv[2], "w"), indent=1); sys.stdout.flush(); os._exit(0)
