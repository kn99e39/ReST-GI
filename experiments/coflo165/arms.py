"""arms.py SCENE OUT.npz ARM..: worklog 165: one of the three Spaceship scenes (experiments/coflo162/three.py) with every order composed (16, explicit_total: no generator is in it) under several treatments of the
chain surfaces, whose states no camera reads. An ARM is STATE,COARSE[,SEED]:

  STATE   flux: they hold their flux alone (the default);  rule: what the price says, as on every other patch;  all: every direction their responses tell apart (FirstHitRenderer(unread=));
          xF: the rule with F times the price on these patches alone (F < 1: more directions; split_states.worth wrapped here, as experiments/coflo158e/dull.py did);
          metal: the metal holds its flux alone, the canopy (a compiled dielectric) its directions;  canopy: the other way round (the ``unseen`` of SplitResponse narrowed here);
          dark: they answer nothing to the light of the state (their responses set to zero here): what is missing then is all the light that the state carries over them
  COARSE  how many direction bins a link to them may fill (ClusterRelation(coarse=); 4 is the default, 1 the limit of every other link)
  SEED    of the renderer and of the camera's numbers (default 0: the same in every arm, so that two arms differ by their states alone)

Kept for every arm: the images without noise (ARMS_IMAGES x ARMS_SPP samples, 16 x 16 by default, no Reconstructor) at the frames 0, 16, 32 of the measured motion, numbers held, peak memory; and once the path-traced references and which thing every pixel shows."""
import gc, json, os, sys, time
sys.path[:0] = ["C:/Projects/ReST-GI/experiments/coflo162"]
import three as T, torch, numpy as np
from coflo.rendering import first_hit as F
from coflo.transport import compose as K
from coflo.physical.interop import bool_torch, index_torch
S, mi = T.S, T.mi
scene, out, arms = sys.argv[1], sys.argv[2], sys.argv[3:]
ORDERS, FRAMES = int(os.environ.get("ARMS_ORDERS", 16)), tuple(int(k) for k in os.environ.get("ARMS_FRAMES", "0,16,32").split(","))
SPP, IMAGES = int(os.environ.get("ARMS_SPP", 16)), int(os.environ.get("ARMS_IMAGES", 16))
from coflo.transport import split_states as SS
worth, dull = SS.worth, None


def priced(factor):
    def f(carrier, patches, albedo, strayed, numbers, price):
        pick = worth(carrier, patches, albedo, strayed, numbers, price)
        return pick if factor == 1 else torch.where(dull[patches], worth(carrier, patches, albedo, strayed, numbers, price * factor), pick)
    return f
s = T.Three(scene).compile(); d = s.canopy(); truth = T.references(scene); H, W, _ = truth[0].shape
def every(*a, generator=None, geometry=None, **k): return K.explicit_total(*a, orders=ORDERS, **k)
F.coflo_total = every


def shown(car, chains):
    """[H, W] int8: what the middle of every pixel shows first: 0 nothing of the carrier, 1 the ground within 6.1 of the middle, 2 the ground further out, 3 a pillar, 4 the ship where a state is read, 5 the ship's chain surfaces."""
    sc = s.adapter.mitsuba_scene; i = mi.UInt32(np.arange(W * H))
    ray, _ = sc.sensors()[0].sample_ray(0., .5, mi.Point2f((mi.Float(i % W) + .5) / W, (mi.Float(i // W) + .5) / H), mi.Point2f(.5)); si = sc.ray_intersect(ray)
    surface = index_torch(s.adapter.shape_index(si)).long(); ok = bool_torch(si.is_valid()) & (surface >= 0) & (surface < len(car.specs))
    p = np.stack([np.array(si.p.x), np.array(si.p.z)], 1); near = torch.as_tensor((np.abs(p) < 6.1).all(1), device=surface.device)
    name = [x.shape_id for x in car.specs]; ground = torch.tensor([n.startswith("Backdrop") for n in name], device=surface.device); pillar = torch.tensor([n.startswith("Pillar_") for n in name], device=surface.device)
    at = surface.clamp(0, len(name) - 1); kind = torch.where(ground[at], torch.where(near, 1, 2), torch.where(pillar[at], 3, torch.where(chains.surfaces[at], 5, 4)))
    return torch.where(ok, kind, 0).to(torch.int8).cpu().numpy().reshape(H, W)


kept, rows = {f"reference_{k}": truth[k].astype(np.float32) for k in FRAMES}, []
for arm in arms:
    state, coarse, *seed = arm.split(","); seed = int(seed[0]) if seed else 0
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    s.place(S.path_of(FRAMES[0]), mitsuba=True)
    factor = float(state[1:]) if state.startswith("x") else 1.
    if factor != 1 and dull is None:                                    # (which patches these are: from a renderer that is dropped again)
        r = s.renderer(None, medium=d, chains=dict(count=1 << 20), reconstructor=None); dull = r.chains.unread.clone(); del r; gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    SS.worth = priced(factor)
    made = F.SplitResponse
    if state in ("metal", "canopy"):                                    # (the canopy's patches: those of glass objects, Ship.clear)
        F.SplitResponse = lambda *a, unseen=None, **k: made(*a, unseen=None if unseen is None else unseen & (~s.clear if state == "metal" else s.clear), **k)
    try:
        r = s.renderer(None, medium=d, chains=dict(count=1 << 20), reconstructor=None, unread="rule" if state.startswith("x") else "flux" if state in ("dark", "metal", "canopy") else state, clusters=dict(coarse=float(coarse)), seed=seed)
        F.SplitResponse = made
        if state == "dark":
            st = r.states; idx = torch.nonzero(r.chains.unread[st.split.flat_patches])[:, 0]
            st.matrix[idx] = 0; st._level[idx] = 0
            if st._uneven is not None and bool((st._own[idx] >= 0).any()): st._uneven[st._own[idx][st._own[idx] >= 0].long()] = 0
            st._by_flux = [(dom, at, torch.zeros_like(M)) for dom, at, M in st._by_flux]
        for _ in range(2): r.update()
    except torch.OutOfMemoryError as e:                                 # (an arm that does not fit the card is left out and said)
        print(f"{scene} {arm:10s} does not fit: {str(e)[:150]}", flush=True); rows.append(dict(arm=arm, fits=False)); json.dump(rows, open(out.replace(".npz", ".json"), "w"), indent=1)
        SS.worth, F.SplitResponse = worth, made; r = None; gc.collect(); torch.cuda.empty_cache(); continue
    SS.worth = worth
    sp = r.states.split; held = sum(len(p) * p.op.numbers for p in sp.parts); dull = r.chains.unread.clone()
    row = dict(arm=arm, held=int(held), held_on_chain=int(sum(int(dull[p.patches].sum()) * p.op.numbers for p in sp.parts)), lobed=len(sp.lobed_patches), full=len(sp.full_patches), chain_patches=int(dull.sum()), patches=int(s.carrier.NP))
    for k in FRAMES:
        s.place(S.path_of(k), mitsuba=True)
        for _ in range(3): r.update()
        if f"shown_{k}" not in kept: kept[f"shown_{k}"] = shown(s.carrier, r.chains)
        kept[f"{arm}_{k}"] = np.mean([r.image(SPP, 1000 + 7 * j + 100000 * seed)[0].cpu().numpy().reshape(H, W, 3).astype(np.float64) for j in range(IMAGES)], 0).astype(np.float32)
    row.update(gb=torch.cuda.max_memory_allocated() / 2 ** 30, reserved=torch.cuda.max_memory_reserved() / 2 ** 30, seconds=time.time() - t0); rows.append(row)
    x, y = kept[f"{arm}_{FRAMES[0]}"].astype(np.float64), truth[FRAMES[0]]
    print(f"{scene} {arm:10s} numbers held {held} ({row['held_on_chain']} on chain surfaces), lobed {row['lobed']}, full {row['full']}, chain patches {row['chain_patches']} of {row['patches']}; frame {FRAMES[0]}: light {x.sum() / y.sum():.4f}; torch {row['gb']:.1f} GB (reserved {row['reserved']:.1f}), {row['seconds']:.0f} s", flush=True)
    np.savez_compressed(out, **kept); json.dump(rows, open(out.replace(".npz", ".json"), "w"), indent=1)
    del r, sp; gc.collect()
sys.stdout.flush(); os._exit(0)
