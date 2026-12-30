"""ship_frame.py OUT [--time] LABEL=FILE ..: the Spaceship in motion with its canopy (experiments/coflo158/ship.py) with trial generators: pictures at frames 0, 16 and 32 without noise (the scene's pixel filter, 256 samples a pixel) and as
they are at 4 samples, against 32,768 path-traced samples; the pixels seen through the canopy apart. FILE "none": the renderer without a generator, whose chains may be of any length. --time: ms of a frame from the edit to the idle device."""
import gc
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "coflo158")]
from ship import *                                                      # noqa: F401,F403  (first)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generators as G                                                  # noqa: E402
import run                                                              # noqa: E402
from types import SimpleNamespace                                       # noqa: E402
from coflo.transport.generator import GlobalGenerator                   # noqa: E402
from coflo.transport.kept_factors import KeptFactors                    # noqa: E402

out, specs, timing = Path(sys.argv[1]), [x.split("=", 1) for x in sys.argv[2:] if not x.startswith("--")], "--time" in sys.argv
s = Ship(True).compile(); d = s.canopy(); car = s.carrier; sur = car.patch_surface[:car.NP].long(); W, H = 640, 360
G.bodies({"ship": torch.tensor([x.shape_id in s.moving for x in car.specs], device="cuda")[sur]})
s.place((0., 0.), mitsuba=True); truth, rows, pics, r = references(), {}, {}, None
glass = {}
for k in truth:                                                         # the pixels whose first surface is the canopy, by the ray through their middle
    s.place(path_of(k), mitsuba=True); s.adapter.scene; sc = s.adapter.mitsuba_scene; sensor = sc.sensors()[0]; i = dr.arange(mi.UInt32, W * H)
    ray, _ = sensor.sample_ray(0., .5, mi.Point2f((mi.Float(i % W) + .5) / W, (mi.Float(i // W) + .5) / H), mi.Point2f(.5)); si = sc.ray_intersect(ray)
    canopy = next(x for x in sc.shapes() if x.id() == "Glass"); glass[k] = np.array(si.is_valid() & (dr.reinterpret_array_v(mi.UInt32, si.shape) == dr.reinterpret_array_v(mi.UInt32, mi.ShapePtr(canopy)))).reshape(H, W)
print("pixels seen through the canopy:", {k: int(v.sum()) for k, v in glass.items()}, flush=True); s.place((0., 0.), mitsuba=True)


def built(plain):
    global r
    r = None; gc.collect(); torch.cuda.empty_cache(); s.place((0., 0.), mitsuba=True)
    r = s.renderer(None if plain else GlobalGenerator(octaves=10, by_place=True).cuda().eval(), medium=d, chains=dict(count=1 << 20), reconstructor=None)
    return r


def score(x, y, on):
    e = errors(x, y); c = np.percentile(y, 99.9); a, b = np.minimum(x, c)[on], np.minimum(y, c)[on]
    return dict(psnr=e["psnr"], median=e["median"], blocks=e["blocks"], light=e["light"], glass_l2=100 * float(np.sqrt(((a - b) ** 2).mean()) / b.mean()), glass_light=100 * float(a.mean() / b.mean()))


state = None
for label, path in specs:
    built(path == "none")                                               # (a renderer of its own for each: one that has had another generator gave NaN here)
    if path != "none":
        r.factors = r.state = None; gc.collect(); torch.cuda.empty_cache(); s.place((0., 0.)); r.coupling.update(); g = r.coupling.patch_geometry(*r.local); rest = SimpleNamespace(x=g.x.clone(), bin_world=g.bin_world.clone()); del g
        m = None if path == "nothing" else G.load(path)[0].requires_grad_(False)
        r.factors = run.Nothing(r.states) if m is None else KeptFactors(m, r.states, .1) if getattr(m, "kind", "plain") == "plain" else run.runtime(m, r, rest)
    row = rows[label] = dict(clean=[], four=[])
    for k in truth:
        s.place(path_of(k - 1)); r.update(); s.place(path_of(k)); r.update(); x = filtered(r, 500 + k, each=16); pics[f"{label}_{k}"] = x.astype(np.float32); row["clean"].append(score(x, truth[k], glass[k]))
        row["four"].append(score(np.mean([r.image(4, 900 + k + 7 * j)[0].cpu().numpy().reshape(H, W, 3) for j in range(1)], 0).astype(np.float64), truth[k], glass[k]))
    if timing:
        t, laps = [], []
        for k in range(-10, 48):
            s.place(path_of(k % 48)); torch.cuda.synchronize(); a = time.perf_counter(); s.place(path_of((k + 1) % 48)); sec = r.update(view=dict(spp=4, seed=k + 60)); r.image(4, k + 60); torch.cuda.synchronize(); t.append(1e3 * (time.perf_counter() - a)); laps.append(dict(sec))
        row["ms"], row["renewed"] = float(np.median(t[10:])), getattr(r.factors, "renewed", None)
        row["stages"] = {q: round(1e3 * float(np.median([v.get(q, 0.) for v in laps[10:]])), 2) for q in laps[-1]}
    mean = lambda e: {q: round(float(np.mean([v[q] for v in e])), 3) for q in e[0]}
    say(label, "| clean", mean(row["clean"]), "| 4 samples", mean(row["four"]), "| ms", round(row.get("ms", 0), 1), "made again", row.get("renewed"), row.get("stages")); out.with_suffix(".json").write_text(json.dumps(rows, indent=1)); np.savez_compressed(out.with_suffix(".npz"), **pics)
os._exit(0)
