"""ours_run.py ROOT plan.jsonl SCENE: this project's renderer (coflo/, as it is by default) on the benchmark's conditions: the open entries of the plan with program "ours" for the scene, in one process. ours_run.sh sets what each scene's own scripts set.

    lr3: the scene of amendment 5 (its shelf off the wall) with the carrier and weights made for it (worklog 140D, 7).
    entry: spp, seed, camera, poses, save as for the other methods; generator: true (the learned Global generator) or false; reconstructor: true (the scene's own, where it has one) or false

Every entry of one process has the same ``generator``. The renderer is warm before the first entry: the light past the standing shapes is gathered (first_hit: points.standing.passes builds). It keeps nothing else from frame to frame, so a run begins 12 frames before the 48 that count.
Wall clock of a frame: from the placing of the objects to the idle device: state and image. The camera of the condition is a copy of the scene's adapter with the moved sensor. The camera's random numbers are the same at every frame of a run, as
the renderer has it for films, and differ from run to run. Files as bench.py leaves them."""
import copy, json, os, sys, time
from pathlib import Path
ROOT, PLAN, NAME = Path(sys.argv[1]), sys.argv[2], sys.argv[3]; HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]
E = [json.loads(l) for l in open(PLAN, encoding="utf8") if l.strip()]; E = [e for e in E if e["program"] == "ours" and e["scene"] == NAME and e["generator"] == (os.environ["OURS_GENERATOR"] == "1") and not (ROOT / "runs" / e["id"] / "meta.json").exists()]
if not E: print("nothing to do", flush=True); os._exit(0)
if NAME == "dining":
    import dining                                                       # first (experiments/coflo150)
    from coflo.training.global_training import load
elif NAME == "lr3":
    import scene as LR                                                  # first (experiments/coflo140c; COFLO140_LR3 and COFLO140C_KEPT: the mended scene and its carrier)
    import drjit as dr; dr.set_flag(dr.JitFlag.AtomicReduceLocal, False)          # (wrong float32 sums on this card; the other scenes' modules do it themselves)
else:
    from three import *                                                 # noqa: F401,F403  (first; experiments/coflo162, THREE_SCENE)
import mitsuba as mi, numpy as np, torch
sys.path.append(str(HERE)); os.environ["BENCH_ROOT"] = str(ROOT)
from bench import card, others
C = json.loads((ROOT / "conditions.json").read_text()); S, W, F = C["scenes"][NAME], C["warm"], C["frames"]; w, h = S["size"]; LEAD = 12
sync = torch.cuda.synchronize
if NAME == "dining":
    model, meta = load(os.environ["COFLO153_MODEL"]); P = meta["settings"]; room = dining.Room(w, h, P["patch_size"], P["budget"], log=lambda s: None).compile(); place = lambda x, **k: room.adapter.place(room.carrier, dining.placement(x), mitsuba=k.get("mitsuba", False))
    place([.5] * 5, mitsuba=True); r = room.renderer(model if os.environ["OURS_GENERATOR"] == "1" else None, links=P["links"], rays=P["rays"]); adapter = room.adapter; what = dict(model=os.environ["COFLO153_MODEL"])
elif NAME == "lr3":
    s = LR.Scene("lr3").compile(); model = LR.GT.load(os.environ["OURS_LR3_MODEL"])[0].requires_grad_(False) if os.environ["OURS_GENERATOR"] == "1" else None; Q = LR.MOVES["lr3"]["ranges"]; at = lambda g, a, x: Q[g][a][0] + (Q[g][a][1] - Q[g][a][0]) * x
    shelf = next(x for x in s.adapter.mitsuba_scene.shapes() if x.id() == "WhitePaint_0001").bbox(); assert abs(float(np.array(shelf.max).ravel()[2]) + .001) < 1e-5, "the shelf is not off the wall"


    def still(v):          # the vase stands: its number, 1.2 / 1.55 in twelve digits, gives -1.5e-13 m, for which the renderer takes it for a thing that moves (protocol, amendment 8)
        assert abs(v) < 1e-9
        return 0.
    groups = lambda x: dict(table=([at("table", "x", x[0]), 0, at("table", "z", x[1])], 45. * x[2]), sofa=([0, 0, at("sofa", "z", x[3])], 0.), vase=([still(at("vase", "x", x[4])), 0, 0], 0.), picture=([at("picture", "x", x[5]), at("picture", "y", x[6]), 0], 0.), plant=([at("plant", "x", x[7]), 0, at("plant", "z", x[8])], 0.))
    place = lambda x, **k: s.place(groups(x), mitsuba=k.get("mitsuba", False)); place([.5, 1, 0, .45 / .55, 1.2 / 1.55, .5, .5, .5, 1], mitsuba=True); adapter = s.adapter; net = os.environ.get("OURS_LR3_NET"); what = dict(model=os.environ["OURS_LR3_MODEL"], reconstructor=net)
    r = LR.FirstHitRenderer(s.adapter, s.carrier, s.operators, s.spatial, model, (s.features, s.frame), **(dict(reconstructor=net) if net else {}))
else:
    s = Three(SCENE).compile(); d = s.canopy(); place = lambda x, **k: s.place(x, **k); place([.5, .5], mitsuba=True); net = str(REPO / f"results/coflo162/three/reconstructor_{SCENE}.pt")          # noqa: F405
    r = s.renderer(s.learned() if os.environ["OURS_GENERATOR"] == "1" else None, medium=d, chains=dict(count=1 << 20), reconstructor=net); adapter = s.adapter; what = dict(model=os.environ.get("COFLO158_GENERATOR"), reconstructor=net)
print(time.strftime("%T"), NAME, "generator", os.environ["OURS_GENERATOR"], "reconstructor", r.reconstructor is not None, flush=True)


def seen(camera):
    """The scene's adapter with the benchmark's camera (own: as it is)."""
    if camera == "own": return adapter
    film, p = S["size"], mi.traverse(adapter.sensor); own = np.array(adapter.sensor.world_transform().matrix, dtype=np.float64).reshape(4, 4); view = copy.copy(adapter)
    view.sensor = mi.load_dict(dict(type="perspective", fov=float(np.ravel(p["x_fov"])[0]), fov_axis="x", near_clip=.01, far_clip=1000., to_world=mi.ScalarTransform4f(np.array(S["camera_motion"][camera]) @ own), film=dict(type="hdrfilm", width=film[0], height=film[1], rfilter=dict(type="box"), pixel_format="rgb"))); view.resolution = tuple(film); return view


views = {c: seen(c) for c in {e["camera"] for e in E}}; poses = {p: np.loadtxt(ROOT / "poses" / p) for p in {e["poses"] for e in E}}; k = 0; x0 = next(iter(poses.values())); standing = getattr(r.points, "standing", None)
while k < 20 or standing is not None and standing.count < standing.passes: place(x0[k % len(x0)]); r.update(); r.image(1, 5); k += 1
print(time.strftime("%T"), f"warm after {k} builds; taken for things that move:", ", ".join(sorted(str(r.tracer.shape_ids[q]) for q in r.tracer.loose)), flush=True)
for i, e in enumerate(E):
    out = ROOT / "runs" / e["id"]; out.mkdir(parents=True, exist_ok=True); x, view, save = poses[e["poses"]], views[e["camera"]], {int(q) for q in e["save"].split(",")} if e["save"] else set(); how = {} if e["reconstructor"] else dict(reconstructor=None); ms = []; before, t0 = card(), time.time()
    beside = [q for q in others() if not q.startswith(f"{os.getpid()},")]; torch.cuda.empty_cache()
    for n in range(W - LEAD, W + F):
        seed = 1000 * e["seed"]; sync(); t = time.perf_counter(); place(x[n]); r.update(view=dict(spp=e["spp"], seed=seed, adapter=view, **how)); y, parts = r.image(e["spp"], seed, adapter=view, **how); sync(); ms.append(1e3 * (time.perf_counter() - t)); assert bool(parts["reconstructed"]) == e["reconstructor"], "the Reconstructor did not do as asked"
        if n in save: z = y.float().cpu().numpy().reshape(h, w, 3); np.concatenate([z, np.ones((h, w, 1), np.float32)], 2).astype(np.float32).tofile(out / f"frame_{n:05d}.f32")
    (out / "frames.csv").write_text("frame,wall_ms\n" + "".join(f"{W - LEAD + n},{q:.4f}\n" for n, q in enumerate(ms))); beside += [q for q in others() if not q.startswith(f"{os.getpid()},")]
    (out / "meta.json").write_text(json.dumps(dict(entry=e, command=sys.argv, exit=0, seconds=round(time.time() - t0, 2), before=before, after=card(), alone=not beside, beside=beside, made_with=what, vram_gb=round(torch.cuda.max_memory_reserved() / 1e9, 2)), indent=1)); print(time.strftime("%T"), f"{i + 1}/{len(E)} {e['id']}: {np.median(ms[-F:]):.2f} ms" + (" NOT ALONE" if beside else ""), flush=True)
print("done", flush=True); os._exit(0)
