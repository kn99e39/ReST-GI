"""bench.py SCENE OUT.json [--pictures VIEW;VIEW..] [--spp N] [--time] LABEL=FILE ..: generators of the trial in the renderer as it is by default but for links between clusters, on the RTX 5080.
pictures: two halves of N samples a pixel for the scene at rest and with an object moved, as a frame would come (from rest, then the move); error of the whole image in blocks of 8 x 8 pixels, free of noise, against path tracing
(COFLO140C_REFS). time: frames in which one object goes on by a small step or turns, by turns between the generators: ms of a frame with 1 and 4 samples, nothing awaited inside; ms of the generator's stage; factors made again."""

import argparse

from scene import *                                                     # noqa: F403  (first)
import generators as G
import run

sys.path.insert(0, str(ROOT / "experiments" / "ecro_d01b"))
import stats_b as SB                                                    # noqa: E402
from coflo.physical.stages import Stages                                # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("out"); ap.add_argument("--pictures", default=""); ap.add_argument("--spp", type=int, default=64); ap.add_argument("--time", action="store_true"); ap.add_argument("--unkept", action="store_true"); ap.add_argument("--price", type=float, default=None); ap.add_argument("--pose", default=None, help="the renderer is made with this test's object already moved, and nothing moves after: one picture (--pictures the same name)"); ap.add_argument("generators", nargs="+")
a = ap.parse_args(); scene = Scene(a.scene).compile(); scene.place({}); G.bodies(scene.objects); W, H = scene.adapter.resolution; out = Path(a.out); wait, now = torch.cuda.synchronize, time.perf_counter
if a.pose is not None: scene.place(scene.test(a.pose)[0])
r = FirstHitRenderer(scene.adapter, scene.carrier, scene.operators, scene.spatial, GlobalGenerator().to("cuda").eval(), (scene.features, scene.frame), clusters=True, **({} if a.price is None else dict(price=a.price))); r.factors = None
r.coupling.update(); g = r.coupling.patch_geometry(*r.local); LABELS = Path(os.environ["COFLO140C_KEPT"]) / f"labels_{a.scene}.pt"        # as the renderer has them with nothing moved
if a.pose in (None, "rest"): torch.save(dict(x=g.x.clone(), bin_world=g.bin_world.clone()), LABELS)
rest = SimpleNamespace(**torch.load(LABELS, map_location="cuda")); del g
split = r.states.split; say("on the kernels", r.on_kernels, "| flat patches", len(split.flat_patches), "others", len(split.lobed_patches) + len(split.full_patches))
STEPS = dict(lr3=dict(sofa=("sofa", lambda k: ([0, 0, -.01 * k], 0.)), turning_table=("table", lambda k: ([0, 0, 0], 2. * k))), bmw27=dict(car=("car", lambda k: ([.02 * k, 0, 0], 0.)), turning_car=("car", lambda k: ([0, 0, 0], 1. * k))))[a.scene]
rows, named = dict(scene=a.scene, generators={}), lambda *x: "_".join(x).replace(" ", "_").replace("%", "percent").replace(",", "")
def take(spec):
    label, path = spec.split("=", 1)
    if path == "exact": return label, Exact(r, scene.P["depth"])
    if "+" in path: x, y = (G.load(q)[0].requires_grad_(False) for q in path.split("+")); return label, run.Filled(x, y, r, rest)
    if path.startswith("traced:"): key = Path(path[7:]).parent.name; return label, run.Scaled(G.load(path[7:])[0].requires_grad_(False), torch.load(Path(os.environ["COFLO140C_REFS"]).parent / "traced" / "ratios_lr3.pt")[key], r, rest)
    if path == "nothing": return label, Nothing(r.states)               # no learned light: what the generator is worth in a picture
    m = G.load(path)[0].requires_grad_(False)
    if a.unkept: return label, run.Unkept(m, r, rest)
    return label, (KeptFactors(m, r.states, .1) if getattr(m, "kind", "plain") == "plain" else run.runtime(m, r, rest))
def fixed_tables():
    """The relation's two tables of form factors (1.3 GB each in BMW27) in one place for good, as Lean has them: made anew at every build they leave holes that nothing else fits into."""
    rel = r.coupling.rel; r.coupling._tables.pop("geometry", None)
    if hasattr(rel, "_known"): return                                          # (since dc43c291 the relation keeps both tables in one place itself)
    if rel._far is not HOLD[0]: rel._far = rel._blank = None; gc.collect(); torch.cuda.empty_cache(); rel._far = HOLD[0].zero_(); rel.program.far_factors(rel.stood, rel._given[1], rel._stood_links, rel._far)
    rel._blank = HOLD[1].copy_(rel._far); gc.collect(); torch.cuda.empty_cache()
if a.unkept and not hasattr(r.coupling.rel, "_known"): r.coupling._tables.pop("geometry", None); r.coupling.rel._far = r.coupling.rel._blank = None; gc.collect(); torch.cuda.empty_cache(); HOLD = [torch.empty((scene.carrier.NP,) * 2, dtype=torch.float32, device="cuda") for _ in range(2)]
for spec in a.generators:
    r.factors = r.state = None; gc.collect(); torch.cuda.empty_cache(); label, r.factors = take(spec); row = rows["generators"][label] = dict(pictures={}, time={})
    for n in [v for v in a.pictures.split(";") if v]:
        if a.pose is not None: assert n == a.pose; r.state = None; fixed_tables(); r.update()
        elif a.unkept: r.state = None; gc.collect(); torch.cuda.empty_cache(); scene.place(scene.test(n)[0]); r.coupling.update(); fixed_tables(); r.update()        # nothing is kept of a frame before
        else: scene.place({}); r.update(); scene.place(scene.test(n)[0]); r.update()
        half = []; moved = scene.test(n)[1].cpu().numpy(); at = seen(scene)
        for h in (0, 1):
            if a.unkept:                                                        # (many small images, their mean: the records of one are as many as its samples)
                parts = [r.image(4, 77000 + 1000 * h + i)[1] for i in range(a.spp // 4)]; p = {k: sum(q[k] for q in parts) / len(parts) for k in ("EMIT", "L1", "H")}; del parts
            else: _, p = r.image(a.spp, 77000 + h)
            half.append({k: p[k].float().cpu().numpy().reshape(H, W, 3) for k in ("EMIT", "L1", "H")})
        z = np.load(Path(os.environ["COFLO140C_REFS"]) / f"{named(a.scene, n)}.npz"); y, on = z["R0"].sum(1), z["surface"]; x = [q["L1"] + q["H"] for q in half]; s = SB.debiased(x[0], y[0], x[1], y[1], on)
        part = {}
        if moved.any():                                                         # the pixels on the object alone
            here = on & (at >= 0) & moved[np.maximum(at, 0)]; q = SB.debiased(x[0], y[0], x[1], y[1], here); part = dict(object=float(q["eps"]), object_se=float(q["se"]), object_light=float(SB.lum((x[0] + x[1]) / 2)[here].sum() / SB.lum(y.mean(0))[here].sum()))
        row["pictures"][n] = dict(**part, error=float(s["eps"]), standard_error=float(s["se"]), light=float(SB.lum((x[0] + x[1]) / 2)[on].sum() / SB.lum(y.mean(0))[on].sum())); np.savez_compressed(out.with_name(f"{out.stem}_{named(label, n)}.npz"), image=(x[0] + x[1]) / 2 + half[0]["EMIT"])
        say(label, n, {k: round(100 * v, 2) for k, v in row["pictures"][n].items()})
    for step, (group, at) in (STEPS.items() if a.time else ()):
        t_ = {}
        for spp in (1, 4):
            t_[spp] = []
            for k in range(26):
                wait(); t = now(); scene.place({group: at(1 + k % 12)}, mitsuba=False); r.update(); r.image(spp, 100 + k); wait(); t_[spp].append(1e3 * (now() - t))
        lap, marks, stage, gone = Stages.lap, [], [], []
        def lap_(self, what, *x, **y): wait(); v = lap(self, what, *x, **y); marks.append((what, now())); return v
        Stages.lap = lap_
        for k in range(12):
            wait(); marks.clear(); last = now(); scene.place({group: at(1 + k)}, mitsuba=False); r.update(); wait(); ms = {}
            for what, t1 in marks: ms[what] = ms.get(what, 0.) + 1e3 * (t1 - last); last = t1
            stage.append(ms); gone.append(r.factors.renewed)
        Stages.lap = lap
        row["time"][step] = dict(frame_1=float(np.median(t_[1][8:])), frame_4=float(np.median(t_[4][8:])), renewed=float(np.median(gone[2:])), patches=int(scene.objects[group].sum()), stages={k: float(np.median([m.get(k, 0.) for m in stage[2:]])) for k in stage[-1]})
        say(label, step, {k: round(v, 2) for k, v in row["time"][step].items() if k != "stages"}, {k: round(v, 2) for k, v in row["time"][step]["stages"].items()})
    row["memory_gb"] = torch.cuda.max_memory_allocated() / 1e9; torch.cuda.reset_peak_memory_stats(); out.write_text(json.dumps(rows, indent=1), encoding="utf8")
say("OK"); sys.stdout.flush(); os._exit(0)
