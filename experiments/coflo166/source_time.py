"""source_time.py GENERATOR.pt OUT.json [ARM..]: worklog 166: LR3 (no environment, one lamp) with the sofa moving or the table turning, 4 samples: the time of a frame and of its steps, and whether the source state is the
same, as the light of the lamp is asked in five ways. After experiments/coflo140c/source_time.py of 2026-12-30 (not in git), which switched the light past the standing shapes on by hand.

  anew      every point of every patch asks the lamp at every build (FirstHitRenderer(sky=None): what a scene without an environment did before this worklog)
  standing  the light past the shapes that stand is kept (StandingLight); every ray of the patches that stand asks what the moving shapes take
  shaded    .. only the rays that the box of a moving shape can stop ask that (DirectSource._ask_shaded)
  kept      the rays that bring light are kept one by one (KeptRays), at every point of every patch
  shared    .. at a build's share of the points (DirectSource.step, 2^21 in all): the default from this worklog on

Times: medians over 30 frames after 80 builds (the light that stands is gathered by then); ``frame``: place + update() + image(4), the steps one after the other; ``beside``: place + update(view=) + image(4), the steps in
streams where they can be. The source state: flux per patch, per patch and direction bin, and where on a patch the light lies (mean u, v), each as the mean of 6 seeds, against ``anew``, with what two halves of ``anew`` differ by."""
import json, sys
sys.path[:0] = ["C:/Projects/ReST-GI/experiments/coflo140c"]
from scene import *                                                     # noqa: F401,F403  (first)
import generators as G
from coflo.transport.direct_source import TAKEN
ARMS = sys.argv[3:] or ["anew", "standing", "shaded", "kept", "shared"]
s = Scene("lr3").compile(); s.place({}); G.bodies(s.objects); wait, now = torch.cuda.synchronize, time.perf_counter
model = G.load(sys.argv[1])[0].requires_grad_(False)
STEPS = dict(sofa=("sofa", lambda k: ([0, 0, -.01 * k], 0.)), table=("table", lambda k: ([0, 0, 0], 2. * k)))


def renderer(arm):
    r = FirstHitRenderer(s.adapter, s.carrier, s.operators, s.spatial, model, (s.features, s.frame), clusters=True, reconstructor=None, sky=None if arm == "anew" else "auto")
    p = r.points
    if arm in ("standing", "shaded"):
        p._kept.serves = lambda *_: False
    if arm == "standing":
        p._ask_shaded = lambda seed, some, suns, skies: (p.ask_apart(seed, some, suns, skies, TAKEN), lambda: False)
    if arm == "kept":
        p.step = np.ones_like(p.step)
    say(arm, "| two parts:", "no" if p.sky is None else f"yes (a sky: {p.sky.has_sky})", "| standing light:", p.standing is not None, "| points a build", int(sum((p.side // k) ** 2 for k in p.step)), "of", int(s.carrier.NP) * p.cells, "| rays a point that is not flat", p.rays, "|", r.unmapped or "-")
    return r


def state(r, seed):
    """(flux per patch [NP], per patch and bin [NP, NB], mean place [NP, 2]) of the source state of one build."""
    m = r.points.add(r.adapter, r.states.incident(moments=True), seed, None if r.chains is None else r.chains.patches).moments.view(s.carrier.NP, -1, 5, 3).double().sum(3)
    flux = m[:, :, 0].sum(1)
    return flux, m[:, :, 0], m[:, :, 1:3].sum(1) / flux.clamp_min(1e-30)[:, None]


rows, base = [], None
for arm in ARMS:
    s.place({}); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); r = renderer(arm); row = dict(arm=arm, points=int(sum((r.points.side // k) ** 2 for k in r.points.step)))
    for step, (g, at) in STEPS.items():
        for k in range(80): s.place({g: at(1 + k % 12)}, mitsuba=False); r.update()
        t, laps, b = [], [], []
        for k in range(30):
            wait(); a = now(); s.place({g: at(1 + k % 12)}, mitsuba=False); sec = r.update(); r.image(4, 100 + k); wait(); t.append(1e3 * (now() - a)); laps.append(dict(sec))
        for k in range(36):
            wait(); a = now(); s.place({g: at(1 + k % 12)}, mitsuba=False); r.update(view=dict(spp=4, seed=200 + k)); r.image(4, 200 + k); wait(); b.append(1e3 * (now() - a))
        row[step] = dict(frame=float(np.median(t[4:])), beside=float(np.median(b[6:])), steps={q: round(1e3 * float(np.median([v.get(q, 0.) for v in laps[4:]])), 2) for q in laps[-1]})
        say(arm, step, f"frame {row[step]['frame']:.1f} ms, steps beside each other {row[step]['beside']:.1f} ms", row[step]["steps"])
    if r.points.standing is not None:
        row.update(kept_mb=(r.points.standing.nbytes() + r.points._kept.nbytes()) / 2 ** 20, passes=r.points.standing.count, near=r.points._kept.near, stopped=r.points._kept.stopped, rays_kept=getattr(r.points._kept, "count", 0))
    got = []
    for z in (0., -.12):
        s.place({"sofa": ([0, 0, z], 0.)}, mitsuba=False); r.update(); got.append([state(r, 100 + k) for k in range(6)])
    row["gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    if base is None: base = got
    sofa = s.objects["sofa"].cuda(); off = lambda x, y, on: 100 * float((x - y)[on].norm() / x[on].norm().clamp_min(1e-30)); mean = lambda q, j, part=slice(None): torch.stack([v[j] for v in q[part]]).mean(0)
    row["state"] = []
    for k, z in enumerate((0., -.12)):
        x = mean(base[k], 0); near = ~sofa & ((mean(base[0], 0) - mean(base[1], 0)).abs() > .05 * mean(base[0], 0).clamp_min(1e-9)) & (mean(base[0], 0) > 0)
        for name, on in (("all", x > -1), ("the sofa", sofa), ("what stands and changes with the sofa's place", near)):
            lit = on & (x > 1e-6 * x.max())
            e = dict(sofa=z, patches=name, count=int(on.sum()), light=float(mean(got[k], 0)[on].sum() / x[on].sum()), by_patch=off(x, mean(got[k], 0), on), by_patch_noise=off(mean(base[k], 0, slice(0, 3)), mean(base[k], 0, slice(3, 6)), on),
                     by_bin=off(mean(base[k], 1), mean(got[k], 1), on), by_bin_noise=off(mean(base[k], 1, slice(0, 3)), mean(base[k], 1, slice(3, 6)), on),
                     place=float((mean(got[k], 2) - mean(base[k], 2))[lit].norm(dim=1).mean()), place_noise=float((mean(base[k], 2, slice(0, 3)) - mean(base[k], 2, slice(3, 6)))[lit].norm(dim=1).mean()),
                     own_noise=off(mean(got[k], 0, slice(0, 3)), mean(got[k], 0, slice(3, 6)), on))
            row["state"].append(e)
            say(f"{arm}, sofa at {z}: {name}, {e['count']} patches: light over anew {e['light']:.4f}; by patch {e['by_patch']:.2f} % (two halves of anew {e['by_patch_noise']:.2f} %, of this arm {e['own_noise']:.2f} %); by patch and bin {e['by_bin']:.2f} % ({e['by_bin_noise']:.2f} %); place on the patch {e['place']:.4f} ({e['place_noise']:.4f})")
    rows.append(row); json.dump(rows, open(sys.argv[2], "w"), indent=1)
    del r; gc.collect()
sys.stdout.flush(); os._exit(0)
