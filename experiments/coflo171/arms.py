"""arms.py OUT ARM..: worklog 171, the scene of COFLO171_SCENE (lr3 | pillars | dining): the image, the frame time and the memory of the renderer when the forms of its states are chosen by another measure of what
strays (lib171.measure; coflo/ itself is not changed). After experiments/coflo170/arms.py.

  ARM   comma separated:  gen=0 (LR3: no generator, the light scattered twice alone) ; time=0 (no frame times) ; stat=mean|q95|worst (what strays over the incident directions; mean: the present rule) ; area=0 (every patch counts as one nominal area) ;
        equal=1 (a budget of the floats that the present rule holds at its price, read from forms_<scene>.json: split_states.within finds the price) ; price=P | price=none (every direction) ;
        every=NAME (the patches of results/coflo171/NAME.npy hold every direction their response tells apart, whatever the rule says: LR3's armrest) ; seed=S (of the renderer and of the camera's numbers)
  OUT   OUT.json (one row an arm, written after every arm; an arm that is there is not run again), OUT_<arm>.npz (the images without noise, the numbers every patch holds),
        OUT_maps.npz (the patch in every pixel at every frame), OUT_reference.npz (LR3: the path-traced references, made here once, two halves of ARMS_PT samples)

Every arm: floats held (StateSplit.held) and their parts; what the budget found; the frame in motion at 4 and 1 samples (place, update(view=), image; two runs of 30 frames each, their medians) and the steps of a
build one after the other; the largest memory; the images at the scene's frames without noise (lib171.picture, 256 samples a pixel, no Reconstructor) against the path-traced reference (whole image; the regions
are cut by report171.py from the kept images). One renderer at a time; an arm that does not fit is said and left out."""
import json, os, sys, time
import lib171 as A
from lib171 import SS, np, torch
from coflo.rendering import first_hit as F
out, arms = sys.argv[1], sys.argv[2:]; Z = A.load(); car, NP, scene, H, W = Z.car, Z.car.NP, Z.scene, Z.H, Z.W
sync, now = torch.cuda.synchronize, time.perf_counter
IMAGES, SPP, RUN, PT = int(os.environ.get("ARMS_IMAGES", 16)), int(os.environ.get("ARMS_SPP", 16)), int(os.environ.get("ARMS_RUN", 30)), int(os.environ.get("ARMS_PT", 768))
used = lambda: (lambda free, total: (total - free) / 2 ** 30)(*torch.cuda.mem_get_info())
FIRST = used()
show = lambda v: np.where((v := np.clip(v, 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055)
blocks = lambda v: v[:H // 8 * 8, :W // 8 * 8].reshape(H // 8, 8, W // 8, 8, 3).mean((1, 3))


def against(x, y):
    """light %, L2 %, PSNR (sRGB, white at 1) dB, blocks of 8 x 8 pixels % (worklog 165's measures)."""
    return dict(light=100 * (x.sum() / y.sum() - 1), l2=100 * np.linalg.norm(x - y) / np.linalg.norm(y), db=float(-10 * np.log10(((show(x) - show(y)) ** 2).mean() + 1e-30)), blocks=100 * np.linalg.norm(blocks(x) - blocks(y)) / np.linalg.norm(blocks(y)))


truth, twice = dict(Z.truth), {}
FORMS = np.load(A.OUT + f"forms_{scene}.npz")                           # what forms.py found every patch to hold under every measure, without a renderer


def in_forms(how):
    """The name under which forms.py kept this arm's numbers per patch (None: an arm that forms.py does not have)."""
    if "every" in how or "holds" in how: return None
    if how.get("price") == "none": return "held_every_direction"
    if "price" in how: return "held_price_" + how["price"] if how.get("stat", "mean") == "mean" and how.get("area", "1") != "0" else None
    name = how.get("stat", "mean") + ("" if how.get("area", "1") != "0" else "_noarea")
    if how.get("equal") != "1": return "held_mean" if name == "mean" else None
    return "held_" + {"mean": "mean_by_budget", "mean_noarea": "noarea"}.get(name, name)


if scene == "lr3":                                                      # the references: traced once, before any renderer holds memory
    file = out + "_reference.npz"; kept = dict(np.load(file)) if os.path.exists(file) else {}
    for k in truth:
        if f"halves_{k}" not in kept:
            t0 = time.time(); Z.place(k, mitsuba=True); kept[f"halves_{k}"] = A.path_traced(Z.s, PT); Z.place(k, mitsuba=False); np.savez_compressed(file, **kept)
            print(f"lr3 frame {k}: path traced, two halves of {PT} samples, {time.time() - t0:.0f} s; the halves differ by {100 * np.linalg.norm(kept[f'halves_{k}'][0] - kept[f'halves_{k}'][1]) / np.linalg.norm(kept[f'halves_{k}'].mean(0)):.2f} % (L2)", flush=True)
        if f"twice_{k}" not in kept:
            t0 = time.time(); Z.place(k, mitsuba=True); kept[f"twice_{k}"] = A.scattered_twice(Z.s, PT); Z.place(k, mitsuba=False); np.savez_compressed(file, **kept)
            print(f"lr3 frame {k}: the light scattered twice, path traced, two halves of {PT} samples, {time.time() - t0:.0f} s; the halves differ by {100 * np.linalg.norm(kept[f'twice_{k}'][0] - kept[f'twice_{k}'][1]) / np.linalg.norm(kept[f'twice_{k}'].mean(0)):.2f} % (L2)", flush=True)
        truth[k] = kept[f"halves_{k}"].astype(np.float64).mean(0); twice[k] = kept[f"twice_{k}"].astype(np.float64).mean(0)
    kept = None; A.free()
    try:
        import drjit as dr; dr.flush_malloc_cache()               # (what the path tracer held: it is no memory of torch, and the arms need the card)
    except Exception as e: print('drjit:', repr(e)[:100], flush=True)
H0 = json.load(open(A.OUT + f"forms_{scene}.json"))["held"]
rows = json.load(open(out + ".json")) if os.path.exists(out + ".json") else []
maps = dict(np.load(out + "_maps.npz")) if os.path.exists(out + "_maps.npz") else {}
here = 0
for arm in arms:
    if any(row["arm"] == arm and row.get("fits") for row in rows):
        continue
    how = dict(a.split("=") for a in arm.split(",")); seed = int(how.get("seed", 0)); settings = dict(seed=seed)
    A.free(); torch.cuda.reset_peak_memory_stats(); idle, t0 = used(), time.time(); Z.place(next(iter(truth)), mitsuba=True)
    made, rule = F.SplitResponse, A.measure(how.get("stat", "mean"), how.get("area", "1") != "0")
    try:
        if how.get("equal") == "1": settings["budget"] = H0
        if "price" in how: settings["price"] = None if how["price"] == "none" else float(how["price"])
        if "every" in how:
            on = torch.zeros(NP, dtype=torch.bool, device=car.device); on[torch.as_tensor(np.load(A.OUT + how["every"] + ".npy"), device=car.device).long()] = True
            F.SplitResponse = lambda *a, every=None, **k: made(*a, every=on if every is None else every | on, **k)
        base = torch.cuda.memory_allocated() / 2 ** 30
        with rule:
            r = (Z.make0 if how.get("gen") == "0" else Z.make)(**settings)
        F.SplitResponse = made; r.update()
        sp = r.states.split; said = r.states.budgeted; standing = getattr(r.points, "standing", None); k = 0
        row = dict(arm=arm, fits=True, settings=settings, how=how, patches=int(NP), held=int(sp.held()), present=int(H0), flat=len(sp.flat_patches), lobed=len(sp.lobed_patches), full=len(sp.full_patches),
                   parts=[(int(p.op.numbers), len(p)) for p in sp.parts], chain_patches=0 if r.chains is None else int(r.chains.unread.sum()))
        if said is not None:
            row["budgeted"] = dict({q: said[q] for q in ("budget", "holds", "price", "at_price", "counted", "held", "left", "refused")}, dealt=len(said["dealt"]))
        peak = 0.
        while k < Z.warm or standing is not None and standing.count < standing.passes:
            Z.place(k); r.update(); r.image(1, 5); k += 1
        row["warm"] = k
        for spp in (4, 1) if how.get("time") != "0" else ():
            runs = []
            for run in range(2):
                t = []
                for k in range(RUN + 4):
                    sync(); a = now(); Z.place(k + 7 * run); r.update(view=dict(spp=spp, seed=100 + k)); r.image(spp, 100 + k); sync(); t.append(1e3 * (now() - a)); peak = max(peak, used())
                runs.append(float(np.median(t[4:])))
            row[f"ms_{spp}"], row[f"ms_{spp}_runs"] = float(np.mean(runs)), runs
        laps = []
        for k in range(16):
            Z.place(k); laps.append(dict(r.update()))
        row["steps"] = {q: round(1e3 * float(np.median([v.get(q, 0.) for v in laps[4:]])), 3) for q in laps[-1]}
        row["build_ms"] = round(sum(row["steps"].values()), 3)
        row.update(gb=torch.cuda.max_memory_allocated() / 2 ** 30, base_gb=base, reserved=torch.cuda.max_memory_reserved() / 2 ** 30, card=peak - idle, card_idle=idle, card_peak=peak, card_first=FIRST, place=len(rows), first=here == 0)
        kept = dict(held=A.numbers_held(sp, NP)); name = in_forms(how)
        row["same_as_forms"] = None if name is None or name not in FORMS.files else bool((kept["held"] == FORMS[name]).all())       # the renderer's states hold what forms.py counted for this measure
        for k in truth:
            for j in (k - 1, k): Z.place(j, mitsuba=scene != "dining"); r.update()
            for _ in range(2): r.update()
            x = A.picture(r, scene, 1000 + 100000 * seed, IMAGES, SPP, parts=scene == "lr3")
            if scene == "lr3":                                          # (without a generator the state's part is the light scattered twice: against that light path traced)
                x, h = x; kept[f"state_{k}"] = h.astype(np.float32)
                if how.get("gen") == "0": row[f"twice_{k}"] = against(h, twice[k])
            kept[f"image_{k}"] = x.astype(np.float32); row[f"frame_{k}"] = against(x, truth[k])
            if f"patch_{k}" not in maps:
                try: maps[f"patch_{k}"] = A.patch_map(r, Z.adapter, H, W); np.savez_compressed(out + "_maps.npz", **maps)
                except Exception as e: print("no map of the patches:", repr(e)[:200], flush=True)
        row["error"] = {q: float(np.mean([row[f"frame_{k}"][q] for k in truth])) for q in ("light", "l2", "db", "blocks")}
        row.update(gb_with_images=torch.cuda.max_memory_allocated() / 2 ** 30, seconds=time.time() - t0)
        np.savez_compressed(f"{out}_{arm.replace('=', '_').replace(',', '_').replace('/', '_').replace(':', '_')}.npz", **kept)
        row.setdefault("ms_4", float("nan")), row.setdefault("ms_1", float("nan")), row.setdefault("ms_4_runs", []), row.setdefault("ms_1_runs", [])
        print(f"{scene} {arm}: held {row['held'] / 1e6:.3f} M floats ({row['held'] - H0:+,} to the present rule; {row['lobed']} lobed of {NP}; parts {row['parts']}); frame {row['ms_4']:.2f} ms at 4 ({[round(v, 2) for v in row['ms_4_runs']]}), "
              f"{row['ms_1']:.2f} at 1 ({[round(v, 2) for v in row['ms_1_runs']]}); build {row['build_ms']:.2f} ms; torch {row['gb']:.2f} GB allocated (on {row['base_gb']:.2f} left by earlier arms), {row['reserved']:.2f} reserved, "
              f"card at most {row['card_peak']:.2f} GB; against path tracing " + "; ".join(f"frame {k}: L2 {row[f'frame_{k}']['l2']:.3f} %, blocks {row[f'frame_{k}']['blocks']:.3f} %, {row[f'frame_{k}']['db']:.3f} dB" for k in truth)
              + f"; the states hold what forms.py counted: {row['same_as_forms']}" + ("".join(f"; scattered twice, frame {k}: light {row[f'twice_{k}']['light']:+.2f} %, L2 {row[f'twice_{k}']['l2']:.3f} %" for k in truth) if how.get("gen") == "0" else "")
              + (f"; budget {said['budget']:,}: price found {said['price']:.4g}, at it {said['at_price']:,}, dealt {len(said['dealt'])}, left {said['left']:,}" if said is not None else "") + f"; {row['seconds']:.0f} s", flush=True)
    except (torch.OutOfMemoryError, ValueError) as e:                   # (more than the card has; or a budget below the flux alone)
        F.SplitResponse = made
        print(f"{scene} {arm} does not fit: {str(e)[:300]}", flush=True); row = dict(arm=arm, fits=False, settings={k: v for k, v in settings.items()}, why=str(e)[:300])
    rows = [q for q in rows if q["arm"] != arm] + [row]; json.dump(rows, open(out + ".json", "w"), indent=1); here += 1
    r = sp = said = standing = laps = kept = x = None; A.free()
print("done", flush=True); sys.stdout.flush(); os._exit(0)
