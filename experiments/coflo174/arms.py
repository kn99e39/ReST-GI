"""arms.py SCENE STATE OUT ARM..: worklog 174 (B7): the fixed samples of the relation against finer sets, every order composed (16, compose.explicit_total: no generator is in it), no Reconstructor.

  SCENE   lr3 (experiments/coflo140c/scene.py, the scene of worklog 166) or pillars (experiments/coflo162/three.py)
  STATE   lr3: rest, or sofa (the sofa 40 cm further back: "sofa 40 cm" of experiments/coflo140c/moves.json);  pillars: the frame of the measured motion (0, 16)
  ARM     SEGMENTS,RAYS[,p][,sN]: segments of a link and rays of a direction bin (ClusterRelation(segments=, rays=)); p: only links that the first sixteen see in part are asked the other segments (partial);
          sN: seed N of the renderer and of the camera's numbers (default 0: the same in every arm, so that two arms differ by their relation alone);  rN: seed N of the renderer alone, the camera's
          numbers as in every other arm (what two askings of the state differ by, without the camera's noise)

Every arm is a renderer built anew at the state: all that stands is found once there, so the segments of every link are known one by one. Kept for every arm (OUT.npz, OUT.json): the image without noise (16 x 16
samples), the incident light that the relation brings to every patch whose state holds the flux itself (all orders from the second on; compose.explicit_total's sum before the last response; nan on the patches
that hold directions), what the relation holds and the memory. For arms with
more than sixteen segments and all of them asked, from the one relation (the coarser sets are the first segments of the finer one): how many links each set sees, in part, not at all; the share of every patch's
directions that its links fill by each set (far_factors on the links with the coefficient of that set), and the part of it through links that the sixteen do not see, through links seen in part, through
narrow ways (a visible share of at most one sixteenth); the same weighted by the light that falls on the senders (their albedo left out; senders that hold directions count as dark there). Once: which patch every pixel shows."""
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import first                                                            # noqa: F401  (first)
import gc, json, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
scene, state, out, arms = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
ORDERS, SPP, IMAGES = int(os.environ.get("ARMS_ORDERS", 16)), int(os.environ.get("ARMS_SPP", 16)), int(os.environ.get("ARMS_IMAGES", 16))
if scene == "lr3":
    sys.path[:0] = [os.path.join(HERE, "..", "coflo140c")]
    import scene as L
    mi = L.mi
    s = L.Scene("lr3").compile()
    put = lambda: s.place({} if state == "rest" else {"sofa": ([0, 0, -.4], 0.)}, mitsuba=True)
    make = lambda **k: L.FirstHitRenderer(s.adapter, s.carrier, s.operators, s.spatial, None, (s.features, s.frame), reconstructor=None, **k)
else:
    sys.path[:0] = [os.path.join(HERE, "..", "coflo162")]
    import three as T
    mi = T.mi
    s = T.Three(scene).compile(); d = s.canopy()
    put = lambda: s.place(T.S.path_of(int(state)), mitsuba=True)
    make = lambda **k: s.renderer(None, medium=d, chains=dict(count=1 << 20), reconstructor=None, **k)
assert os.path.realpath(sys.modules["coflo"].__file__).startswith(os.path.realpath(str(first.ROOT))), sys.modules["coflo"].__file__
from coflo.rendering import first_hit as F
from coflo.transport import compose as K
from coflo.physical.interop import bool_torch, index_torch, to_torch3
car = s.carrier; NP = int(car.NP); W, H = s.adapter.resolution
got, respond = {}, K._respond


def responded(*a, **k):                                                 # (the last response of explicit_total is the one that is given what the camera reads: the sum of the incident light is its state)
    if len(a) >= 10:                                                    # .. on the patches whose state holds the flux itself; not a number (nan) on those that hold the numbers of directions
        E = torch.full((NP, 3), float("nan"), dtype=torch.float64, device=car.device)
        E[a[0].split.flat_patches] = a[0].flat.sum(1).double(); got["incident"] = E
    return respond(*a, **k)


def every(*a, generator=None, geometry=None, **k): return K.explicit_total(*a, orders=ORDERS, **k)
K._respond, F.coflo_total = responded, every


@torch.no_grad()
def first_patch():
    """[H, W] int32: the patch that the middle of every pixel shows first, -1: none of the carrier (experiments/coflo140c/scene.py, seen)."""
    ad = s.adapter; sc = getattr(ad, "mitsuba_scene", None) or ad.scene; i = mi.UInt32(np.arange(W * H))
    ray, _ = sc.sensors()[0].sample_ray(0., .5, mi.Point2f((mi.Float(i % W) + .5) / W, (mi.Float(i // W) + .5) / H), mi.Point2f(.5)); si = sc.ray_intersect(mi.Ray3f(ray))
    index = ad.shape_index(si)
    try:
        from coflo.physical.tracing import facing, sided
        if sided(ad): si = facing(ad, si, index, ray.d)
    except ImportError:
        pass
    surface, point, way, prim = index_torch(index).long(), to_torch3(si.p), to_torch3(ray.d), index_torch(si.prim_index)
    on = torch.nonzero(bool_torch(si.is_valid()) & (surface >= 0) & (surface < len(car.specs)))[:, 0]
    patch = torch.full((W * H,), -1, dtype=torch.int32, device=car.device)
    patch[on] = car.address(surface[on], point[on], -way[on], prim[on])[0].int()
    return patch.view(H, W).cpu().numpy()


def shares_of(rel):
    """(keys, shares) of a relation's links, by key: receiver and sender as one number; the visible share that the link has now (its coefficient over its reach)."""
    links = rel.links[:rel.held]; key = links[:, 0].long() << 32 | links[:, 1].long(); order = torch.argsort(key)
    reach = links[:, 4].contiguous().view(torch.float32).double(); coef = links[:, 6].contiguous().view(torch.float32).double()
    return key[order], (coef / reach.clamp_min(1e-300))[order]


@torch.no_grad()
def links_of(rel, light, now):
    """What the sets of segments within the relation's say of its links (see the module text). light [NP]: what falls on every patch, as a weight of what it sends. now {segments: shares_of(the arm with so many)}:
    a link between things that stand keeps the segments that pass what stands, and a shape of another body in its way (the ship before a pillar) is asked at every update and not kept by segment: for such links
    the share by the first 16 (64) segments is taken from the arm with 16 (64), which has the same links with these very segments; the share by all of them is the link's own."""
    c, held, dev = rel.segment_counts(), rel.held, car.device
    links, levels = rel.links[:held].clone(), c.shape[2]
    reach, run, C = links[:, 4].contiguous().view(torch.float32).double(), rel.program, rel._given[1]
    share = c[:, 1].double() / c[:, 0].double().clamp_min(1)            # [held, levels]: the visible share by the first 16, 32, .. segments, past what stands
    mine, replaced = links[:, 0].long() << 32 | links[:, 1].long(), {}
    share[:, -1] = links[:, 6].contiguous().view(torch.float32).double() / reach.clamp_min(1e-300)
    for n, (keys, values) in now.items():
        k = (n // 16).bit_length() - 1; at = torch.searchsorted(keys, mine).clamp_max(len(keys) - 1); there = keys[at] == mine
        new = torch.where(there, values[at], 0.); replaced[n] = dict(differ=int(((new - share[:, k]).abs() > 1e-6).sum()), absent=int((~there).sum()), absent_with_share=int((~there & (share[:, k] > 0)).sum())); share[:, k] = new
    M = torch.empty((NP, NP), dtype=torch.float32, device=dev); radiance = (light / car.patch_area.double()).float()

    def brought(coef):                                                  # ([NP] the share of each patch's directions that the links fill with these coefficients, [NP] the same times what the senders hold)
        links[:, 6] = coef.float().view(torch.int32); M.zero_(); run.far_factors(held, C, links, M); torch.cuda.synchronize()
        return M.sum(1).double().cpu().numpy(), (M @ radiance).double().cpu().numpy()
    sets = [16 << k for k in range(levels)]; fine = share[:, -1]; first16 = share[:, 0]
    row = dict(links=int(held), sets=sets, facing={n: float(c[:, 0, k].double().mean()) for k, n in enumerate(sets)}, taken_from_arms=replaced)
    kept = {}
    for k, n in enumerate(sets):
        v = share[:, k]; f, e = brought(reach * v); kept[f"filled_{n}"], kept[f"lit_{n}"] = f, e
        row[f"seen_{n}"] = dict(none=int((v == 0).sum()), part=int(((v > 0) & (v < 1)).sum()), whole=int((v == 1).sum()), filled=float(f.sum()), lit=float(e.sum()),
                                 histogram=torch.histc(v.float(), 17, 0, 1 + 1 / 16).long().tolist())
    which = dict(unseen_by_16=(first16 == 0) & (fine > 0), part=(fine > 0) & (fine < 1), narrow=(fine > 0) & (fine <= 1 / 16), narrow_unseen_by_16=(fine > 0) & (fine <= 1 / 16) & (first16 == 0),
                 whole_by_16_not_fine=(first16 == 1) & (fine < 1), part_by_16=(first16 > 0) & (first16 < 1))
    for name, on in which.items():
        f, e = brought(torch.where(on, reach * fine, 0.)); kept[f"filled_{name}"], kept[f"lit_{name}"] = f, e
        row[name] = dict(links=int(on.sum()), filled=float(f.sum()), lit=float(e.sum()))
    # what the rule "the rest only for links that the sixteen see in part" makes of it: the finest set on those, the sixteen on the others
    f, e = brought(reach * torch.where(which["part_by_16"], fine, first16)); kept["filled_partial"], kept["lit_partial"] = f, e
    row["partial_rule"] = dict(filled=float(f.sum()), lit=float(e.sum()))
    # how far the sixteen are from the finest set link by link, by what the link brings (reach x share, unweighted), and on the links of each kind
    gap = (first16 - fine).abs()
    row["share_16_against_fine"] = dict(mean=float(gap.mean()), rms=float((gap ** 2).mean().sqrt()), largest=float(gap.max()), over_1_16=int((gap > 1 / 16).sum()), over_2_16=int((gap > 2 / 16).sum()), over_4_16=int((gap > 4 / 16).sum()))
    del M
    return row, kept


def save():
    np.savez_compressed(out + ".npz", **kept); json.dump(rows, open(out + ".json", "w"), indent=1)


kept, rows, now = {}, [], {}
for arm in arms:
    segments, rays, *more = arm.split(","); partial, seed = "p" in more, next((int(m[1:]) for m in more if m.startswith("s")), 0); asked = next((int(m[1:]) for m in more if m.startswith("r")), seed)
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); t0 = time.time(); put()
    if "patch" not in kept: kept["patch"] = first_patch()
    try:
        r = make(clusters=dict(segments=int(segments), rays=int(rays), partial=partial), seed=asked); built = time.time() - t0
        for _ in range(3): r.update()
        rel = r.coupling.rel; torch.cuda.synchronize()
        image = np.mean([r.image(SPP, 1000 + 7 * j + 100000 * seed)[0].cpu().numpy().reshape(H, W, 3).astype(np.float64) for j in range(IMAGES)], 0)
        incident = got["incident"].clone(); kept[f"{arm}_image"], kept[f"{arm}_incident"] = image.astype(np.float32), incident.cpu().numpy()
        row = dict(arm=arm, fits=True, patches=NP, built=built, stats={k: int(v) for k, v in rel.stats.items()}, relation_gb=rel.nbytes() / 2 ** 30,
                   masks_gb=0. if rel.masks is None else rel.masks.numel() * 4 / 2 ** 30, spots_gb=0. if rel._stood_spots is None else rel._stood_spots.numel() * 4 / 2 ** 30, hits_gb=(2 * rel.hits.numel() + rel.away.numel()) * 4 / 2 ** 30,
                   gb=torch.cuda.max_memory_allocated() / 2 ** 30, reserved=torch.cuda.max_memory_reserved() / 2 ** 30, light=float(image.sum()), incident=float(incident.nansum()), flux_patches=int(incident[:, 0].isfinite().sum()))
        if int(rays) == 16 and not partial and seed == 0 and asked == 0 and int(segments) < 256: now[int(segments)] = shares_of(rel)
        if int(segments) > 16 and not partial:
            row["links"], more = links_of(rel, incident.sum(1).nan_to_num(0.), now); kept.update({f"{arm}_{k}": v.astype(np.float32) for k, v in more.items()})
        row["seconds"] = time.time() - t0
    except torch.OutOfMemoryError as e:                                 # (an arm that does not fit the card is left out and said)
        row = dict(arm=arm, fits=False, why=str(e)[:200])
    rows.append(row); save()
    print(f"{scene} {state} {arm:12s}", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k not in ("links",)}, flush=True)
    if "links" in row: print("   links:", json.dumps({k: v for k, v in row["links"].items() if not k.startswith("seen_")})[:1500], flush=True)
    r = rel = None; gc.collect(); torch.cuda.empty_cache()
sys.stdout.flush(); os._exit(0)
