"""arms.py SCENE OUT ARM..: worklog 170: the forms of the states by a price and by a budget (FirstHitRenderer(price=, budget=, holds=)), each with what it holds, what it costs and what its image is.

  SCENE  dining (the Dining Room, 512 x 512, its generator of worklog 141B), lr3 (LR3 as the benchmark has it, generator of worklog 140D), pillars (the Spaceship among pillars, worklog 162)
  ARM    comma separated: price=P | budget=N | budget=F@P (F times the floats that the price P holds: counted from the responses alone) ; holds=H ; seed=S (of the renderer and of the camera's numbers) ;
         again=1 (the same arm once more in the process: what the place of an arm in a process does to its memory and time)
  OUT    OUT.json (one row an arm, written after every arm), OUT_<arm>.npz (the images without noise, the numbers every patch holds)

Every arm: the floats of an incident and an outgoing state (StateSplit.held) and how they lie; what the budget found; the frame in motion at 4 and 1 samples (place, update(view=), image; two runs of 30 frames each,
their medians, from the edit to the idle device) and the steps of a build one after the other; the largest memory of the device (torch: allocated, reserved; the card: in use after a frame, less what was in use
before the arm); the images at the scene's frames without noise (16 x 16 samples, no Reconstructor) against the path-traced reference. One renderer at a time; an arm that does not fit is said and left out."""
import gc, json, os, sys, time
ROOT = os.environ["COFLO170_ROOT"]; E = ROOT + "/experiments/"; sys.path.insert(0, ROOT)
import coflo
assert os.path.abspath(coflo.__file__).lower().startswith(os.path.abspath(ROOT).lower()), coflo.__file__
print("coflo:", coflo.__file__, flush=True)
scene, out, arms = sys.argv[1], sys.argv[2], sys.argv[3:]
if scene == "dining":
    sys.path[1:1] = [E + q for q in ("coflo152", "coflo150b", "coflo150a", "coflo150")]
    import dining                                                       # first (experiments/coflo150)
    from profile_moving import path_of
elif scene == "lr3":
    sys.path[1:1] = [E + "coflo140c", E + "coflo140"]
    import scene as LR                                                  # first (experiments/coflo140c)
    import generators as G
else:
    sys.path[1:1] = [E + "coflo162"]
    os.environ.setdefault("COFLO158_GENERATOR", open(f"C:/Projects/ReST-GI/results/coflo162/three/{scene}.generator").read().strip()); os.environ.setdefault("COFLO158_DEVICE", ".85"); os.environ["THREE_SCENE"] = scene
    import three as T
import numpy as np, torch
assert os.path.abspath(coflo.__file__).lower().startswith(os.path.abspath(ROOT).lower()) and sys.modules["coflo"] is coflo
torch.cuda.set_per_process_memory_fraction(.85)
from coflo.transport.split_states import PRICE, SplitResponse
sync, now = torch.cuda.synchronize, time.perf_counter
IMAGES, SPP, RUN = int(os.environ.get("ARMS_IMAGES", 16)), int(os.environ.get("ARMS_SPP", 16)), int(os.environ.get("ARMS_RUN", 30))
used = lambda: (lambda free, total: (total - free) / 2 ** 30)(*torch.cuda.mem_get_info())
FIRST = used()                                                          # what the card holds before this process holds anything but its context (the display and other programs)

if scene == "dining":
    from coflo.training.global_training import load
    model, meta = load(os.environ["COFLO153_MODEL"]); P = meta["settings"]
    room = dining.Room(512, 512, P["patch_size"], P["budget"], log=lambda s: None).compile(); room.place(path_of(0, 48)); car, adapter = room.carrier, room.adapter
    make = lambda **how: room.renderer(model, links=P["links"], rays=P["rays"], reconstructor=None, **how)
    place = lambda k, mitsuba=False: adapter.place(car, dining.placement(path_of(k % 48, 48)), mitsuba=mitsuba)
    M = np.load(os.environ["COFLO153_REFERENCE"]); truth = {k: M[f"frame_{i}"].astype(np.float64) for i, k in enumerate((0, 16, 32))}; WARM, domains = 8, ()
elif scene == "lr3":
    s = LR.Scene("lr3").compile(); s.place({}); G.bodies(s.objects); car, adapter = s.carrier, s.adapter
    model = G.load(os.environ["COFLO140C_KEPT"] + "/generator.pt")[0].requires_grad_(False)
    make = lambda **how: LR.FirstHitRenderer(adapter, car, s.operators, s.spatial, model, (s.features, s.frame), reconstructor=None, **how)
    place = lambda k, mitsuba=False: s.place({"sofa": ([0, 0, -.01 * (1 + k % 12)], 0.)}, mitsuba=mitsuba)
    truth, WARM, domains = {11: None}, 80, ()                           # (frame 11: the sofa 12 cm from its place; the reference is traced below, once)
else:
    S = T.S; s = T.Three(scene).compile(); d = s.canopy(); model = s.learned(); car, adapter = s.carrier, s.adapter
    assert model is not None, "no generator: COFLO158_GENERATOR"
    make = lambda **how: s.renderer(model, medium=d, chains=dict(count=1 << 20), reconstructor=None, **how)
    place = lambda k, mitsuba=False: s.place(S.path_of(k % 48), mitsuba=mitsuba)
    truth, WARM, domains = T.references(scene), 70, d
H, W = next(v for v in [*truth.values(), np.zeros((adapter.resolution[1], adapter.resolution[0], 3))] if v is not None).shape[:2]
print(f"{scene}: {car.NP} patches on {len(car.specs)} surfaces, image {W} x {H}; generator {type(model).__name__}", flush=True)
show = lambda v: np.where((v := np.clip(v, 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055)
blocks = lambda v: v[:H // 8 * 8, :W // 8 * 8].reshape(H // 8, 8, W // 8, 8, 3).mean((1, 3))


def against(x, y):
    """light %, L2 %, PSNR (sRGB, white at 1) dB, blocks of 8 x 8 pixels % (worklog 165's measures)."""
    return dict(light=100 * (x.sum() / y.sum() - 1), l2=100 * np.linalg.norm(x - y) / np.linalg.norm(y), db=float(-10 * np.log10(((show(x) - show(y)) ** 2).mean() + 1e-30)), blocks=100 * np.linalg.norm(blocks(x) - blocks(y)) / np.linalg.norm(blocks(y)))


def traced(k, spp=512, passes=8):
    """The path-traced image of frame k by Mitsuba, on the scene as the renderer has it (LR3: no reference of this placement is kept)."""
    import mitsuba as mi
    place(k, mitsuba=True); sc = adapter.mitsuba_scene
    y = sum(np.array(mi.render(sc, sensor=adapter.sensor, spp=spp, seed=1000 + j), dtype=np.float64)[..., :3] for j in range(passes)) / passes
    place(k, mitsuba=False); return y


def patch_map(r):
    """[H, W] int32: the patch that the middle of every pixel shows first (-1: none), by the renderer's own scene for kernels (experiments/coflo158/partition.py)."""
    eye, ahead, right, up = (np.asarray(x, np.float64).reshape(3) for x in adapter.pinhole())
    x, y = np.meshgrid((np.arange(W) + .5) / W * 2 - 1, 1 - (np.arange(H) + .5) / H * 2)
    dirs = ahead + x[..., None] * right + y[..., None] * up; dirs = (dirs / np.linalg.norm(dirs, axis=2, keepdims=True)).reshape(-1, 3)
    q = torch.tensor(dirs, dtype=torch.float32, device="cuda").contiguous()
    return r.tracer.addressed(torch.tensor(eye, dtype=torch.float32, device="cuda").expand(len(q), 3).contiguous(), q)[0].cpu().numpy().reshape(H, W).astype(np.int32)


counted, mapped, here = {}, False, 0


def floats(r, price):
    """What the states would hold at this price: from the responses alone (nothing is composed)."""
    if price not in counted:
        dull = None if r.chains is None else r.chains.unread
        counted[price] = SplitResponse(car, r.operators, r.spatial, domains=r.medium if isinstance(r.medium, (list, tuple)) else (r.medium,), price=price, unseen=dull).split.held()
        gc.collect(); torch.cuda.empty_cache()
    return counted[price]


rows = json.load(open(out + ".json")) if os.path.exists(out + ".json") else []
counted.update({row["settings"]["price"]: row["held"] for row in rows if row.get("fits") and "price" in row["settings"] and "budget" not in row["settings"]})       # (what earlier arms by a price held)
for arm in arms:
    if any(row["arm"] == arm for row in rows):
        continue
    how = dict(a.split("=") for a in arm.split(",")); seed = int(how.pop("seed", 0)); settings = dict(seed=seed); how.pop("again", None)
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); idle, t0 = used(), time.time(); place(0, mitsuba=True)
    try:
        if "budget" in how and "@" in how["budget"]:                    # (counted with a renderer that is dropped again)
            share, at = how["budget"].split("@")
            if float(at) not in counted:
                r = make(price=float(at)); floats(r, float(at)); assert counted[float(at)] == r.states.split.held(); del r; gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            settings["budget"] = int(float(share) * counted[float(at)])
        elif "budget" in how:
            settings["budget"] = int(float(how["budget"]))
        if "holds" in how: settings["holds"] = float(how["holds"])
        if "price" in how: settings["price"] = float(how["price"])
        base = torch.cuda.memory_allocated() / 2 ** 30                  # what earlier arms of the process left allocated: the peak of this arm stands on it
        r = make(**settings); r.update()
        sp = r.states.split; said = r.states.budgeted; standing = getattr(r.points, "standing", None); k = 0
        if said is None: counted[settings.get("price", PRICE)] = sp.held()
        held = np.ones(car.NP, np.int32)
        for part in sp.parts:
            held[part.patches.cpu().numpy()] = np.maximum(held[part.patches.cpu().numpy()], part.op.numbers)
        row = dict(arm=arm, fits=True, settings=settings, patches=int(car.NP), held=int(sp.held()), flat=len(sp.flat_patches), lobed=len(sp.lobed_patches), full=len(sp.full_patches), parts=[(int(p.op.numbers), len(p)) for p in sp.parts],
                   chain_patches=0 if r.chains is None else int(r.chains.unread.sum()), keeps=bool(sp.keeps((7, 7), (5, 11))))
        if said is not None:
            row["budgeted"] = dict({q: said[q] for q in ("budget", "holds", "price", "at_price", "counted", "held", "left", "refused")}, dealt=len(said["dealt"]), first_dealt=said["dealt"][:20])
        peak = 0.
        while k < WARM or standing is not None and standing.count < standing.passes:
            place(k); r.update(); r.image(1, 5); k += 1
        row["warm"] = k
        for spp in (4, 1):
            runs = []
            for run in range(2):
                t = []
                for k in range(RUN + 4):
                    sync(); a = now(); place(k + 7 * run); r.update(view=dict(spp=spp, seed=100 + k)); r.image(spp, 100 + k); sync(); t.append(1e3 * (now() - a)); peak = max(peak, used())
                runs.append(float(np.median(t[4:])))
            row[f"ms_{spp}"], row[f"ms_{spp}_runs"] = float(np.mean(runs)), runs
        laps = []
        for k in range(16):
            place(k); laps.append(dict(r.update()))
        row["steps"] = {q: round(1e3 * float(np.median([v.get(q, 0.) for v in laps[4:]])), 3) for q in laps[-1]}
        row["build_ms"] = round(sum(row["steps"].values()), 3)
        row.update(gb=torch.cuda.max_memory_allocated() / 2 ** 30, base_gb=base, reserved=torch.cuda.max_memory_reserved() / 2 ** 30, card=peak - idle, card_idle=idle, card_peak=peak, card_first=FIRST, place=len(rows), first=here == 0)
        kept = dict(held=held, area=car.patch_area.cpu().numpy(), surface=car.patch_surface.cpu().numpy())
        if IMAGES:
            for k in truth:
                if truth[k] is None:
                    del r; gc.collect(); torch.cuda.empty_cache(); truth[k] = traced(k); np.savez_compressed(f"{out}_reference.npz", **{f"frame_{k}": truth[k].astype(np.float32)}); r = make(**settings); r.update()
                    for j in range(WARM): place(j); r.update()
                for j in (k - 1, k): place(j, mitsuba=scene != "dining"); r.update()
                for _ in range(2): r.update()
                x = np.mean([r.image(SPP, 1000 + 7 * j + 100000 * seed)[0].cpu().numpy().reshape(H, W, 3).astype(np.float64) for j in range(IMAGES)], 0)
                kept[f"image_{k}"] = x.astype(np.float32); row[f"frame_{k}"] = against(x, truth[k])
                if not mapped:
                    try: kept[f"patch_{k}"] = patch_map(r)
                    except Exception as e: print("no map of the patches:", repr(e)[:200], flush=True)
                    mapped = True
            row["error"] = {q: float(np.mean([row[f"frame_{k}"][q] for k in truth])) for q in ("light", "l2", "db", "blocks")}
        row.update(gb_with_images=torch.cuda.max_memory_allocated() / 2 ** 30, seconds=time.time() - t0)
        np.savez_compressed(f"{out}_{arm.replace('=', '_').replace(',', '_').replace('@', 'at')}.npz", **kept)
        print(f"{scene} {arm}: held {row['held'] / 1e6:.2f} M floats ({row['lobed']} lobed of {car.NP}; parts {row['parts']}); frame {row['ms_4']:.2f} ms at 4 ({row['ms_4_runs']}), {row['ms_1']:.2f} at 1 ({row['ms_1_runs']}); build {row['build_ms']:.2f} ms; "
              f"torch {row['gb']:.2f} GB allocated (on {row['base_gb']:.2f} left by earlier arms), {row['reserved']:.2f} reserved, card at most {row['card_peak']:.2f} GB ({row['card_first']:.2f} before the process); " + (f"against path tracing {row['error']['db']:.3f} dB, L2 {row['error']['l2']:.3f} %, blocks {row['error']['blocks']:.3f} %; " if IMAGES else "")
              + (f"budget {said['budget']:,}: price found {said['price']:.4g}, at it {said['at_price']:,}, dealt {len(said['dealt'])}, left {said['left']:,}; " if said is not None else "") + f"{row['seconds']:.0f} s", flush=True)
    except (torch.OutOfMemoryError, ValueError) as e:                   # (more than the card has; or a budget below the flux alone)
        print(f"{scene} {arm} does not fit: {str(e)[:300]}", flush=True); row = dict(arm=arm, fits=False, settings={k: v for k, v in settings.items()}, why=str(e)[:300])
    rows.append(row); json.dump(rows, open(out + ".json", "w"), indent=1); here += 1
    r = sp = said = standing = part = laps = kept = None; gc.collect(); torch.cuda.empty_cache()     # (nothing of this script keeps the arm's renderer; what stays allocated all the same is the next arm's base_gb. Until 20:38 ``standing`` and ``part`` were not cleared here: LR3, which ran after, has the same rest)
print("done", flush=True); sys.stdout.flush(); os._exit(0)
