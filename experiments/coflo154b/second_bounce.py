"""second_bounce.py scene out.npz out.json reference.npz: WL154B: a scene of worklog 140 (lr3, bmw27; 640 x 360) as the renderer draws it when nothing is asked of it, without a generator: the light that has been scattered twice, without noise, against
path tracing (depth 3 less depth 2, 2,048 samples; made at the first call), and the milliseconds of an update after a thing has moved by a centimetre.

COFLO140_LR3, COFLO140_BMW27: the scene files; COFLO140B_KEPT: where the carrier and the compiled responses are kept (experiments/coflo140b/fast.py loads them)."""
import json, os, sys, time
import coflo                                                            # noqa: F401  (first)
import coflo.transport.split_states as split_states
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "coflo140b")]
split_states.smallest_patches = getattr(split_states, "smallest_patches", None)                 # (fast.py names it at its import; worklog 156A)
from fast import MOVES, Scene, mi, np, torch                            # noqa: E402
from coflo.rendering.first_hit import FirstHitRenderer                  # noqa: E402
name, out, table, reference = sys.argv[1:5]
t = time.time(); scene = Scene(name).compile(); ad, car = scene.adapter, scene.carrier; (W, H), loaded = ad.resolution, time.time() - t
if not os.path.isfile(reference):
    traced = [sum(np.asarray(mi.render(ad.mitsuba_scene, integrator=mi.load_dict(dict(type="path", max_depth=d, rr_depth=100)), spp=32, seed=1000 * d + k))[..., :3].astype(np.float64) for k in range(64)) / 64 for d in (2, 3)]
    np.savez(reference, n2=(traced[1] - traced[0]).astype(np.float32))
y, b = np.load(reference)["n2"].astype(np.float64), lambda z: z[:H // 8 * 8, :W // 8 * 8].reshape(H // 8, 8, W // 8, 8, 3).mean((1, 3))
torch.cuda.empty_cache(), torch.cuda.reset_peak_memory_stats(); t = time.time()
r = FirstHitRenderer(ad, car, scene.operators, scene.spatial, None, (scene.features, scene.frame)); r.update(); torch.cuda.synchronize(); made = time.time() - t
x = sum(r.image(32, 50 + k)[1]["H"].cpu().numpy().reshape(H, W, 3) for k in range(4)) / 4
group, ms = next(iter(MOVES[name]["groups"])), []
for k in range(12):
    scene.place({group: ([0, 0, -.01 * (k + 1)], 0.)}, mitsuba=False); torch.cuda.synchronize(); t = time.perf_counter(); r.update(), torch.cuda.synchronize(); ms.append(1e3 * (time.perf_counter() - t))
s = r.states.split
row = dict(scene=name, patches=int(car.NP), lobed=len(s.lobed_patches), clusters=not r.unclustered, unclustered=r.unclustered, unmapped=r.unmapped, links=int(r.coupling.rel.held), entries=int(r.coupling.rel.count), blocks=float(np.sqrt(((b(x) - b(y)) ** 2).mean()) / y.mean()),
           light=float(x.mean() / y.mean()), moved=group, update_ms=float(np.median(ms[4:])), start_s=made, load_s=loaded, memory_gb=torch.cuda.max_memory_allocated() / 1e9)
np.savez_compressed(out, reference=y.astype(np.float32), image=x.astype(np.float32)); json.dump(row, open(table, "w"), indent=1); print(row, flush=True); os._exit(0)
