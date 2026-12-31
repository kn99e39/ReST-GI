"""reference_moved.py spaceship|lego poses.txt out.npz spp pose ..: path tracing by Mitsuba at poses of the moving parts, which are read from the exported scene.txt.
spaceship: the scene's own integrator (path, max_depth 65) and pixel filter (tent), 640 x 360. lego: volpathmis without a depth limit, box filter, 512 x 512, the scene 100 times as large (ReST-GI, experiments/coflo144/reference.py says why)."""
import os, sys, time
import mitsuba as mi
import numpy as np
mi.set_variant("cuda_ad_rgb")
import drjit as dr
if hasattr(dr.JitFlag, "AtomicReduceLocal"): dr.set_flag(dr.JitFlag.AtomicReduceLocal, False)                        # wrong float32 sums on the RTX 5080 with this Dr.Jit
name, poses, out, spp = sys.argv[1], np.loadtxt(sys.argv[2], ndmin=2), sys.argv[3], int(sys.argv[4])
if name == "lego":
    sys.path.insert(0, "C:/Projects/ReST-GI/experiments/coflo144"); import lego_scene
    big = 100.; scene = lego_scene.build(mi, .05, 512, enlarge=big)[0]; how = mi.load_dict(dict(type="volpathmis", max_depth=-1, rr_depth=64)); per = 8
else: big, per = 1., 64; scene = mi.load_file("C:/Projects/ReST-GI/datasets/" + {"spaceship": "Spaceship/scene.xml", "pillars": "SpaceshipPillars/scene_pillars.xml", "pillarsfloor": "SpaceshipPillars/scene_pillars_floor.xml"}[name], resx=1920, resy=1080); how = mi.load_dict(dict(type="path", max_depth=65))
moves, turns = {}, {}
for line in open(f"C:/Projects/NRC_Scenes/Assets/Media/{ {'lego': 'Lego', 'spaceship': 'Spaceship', 'pillars': 'SpaceshipPillars', 'pillarsfloor': 'SpaceshipPillarsFloor'}[name] }/scene.txt"):
    w = line.split()
    if w[0] == "move": moves[w[1]] = int(w[2]), np.array([float(x) for x in w[6:9]])
    if w[0] == "turn": turns[w[1]] = int(w[2]), int(w[3]), np.array([float(x) for x in w[4:7]]), float(w[7])
params = mi.traverse(scene)
if name != "lego":                                                  # (Mitsuba numbers the shapes without a name at every start anew; the ship is all meshes but one)
    m, t = next(iter(moves.values())), next(iter(turns.values())); ship = [k[:-17] for k in params.keys() if k.endswith(".vertex_positions") and not k.startswith(("Backdrop", "Pillar"))]; assert len(ship) == len(moves); moves, turns = dict.fromkeys(ship, m), dict.fromkeys(ship, t)
get = lambda n, k: np.array(params[f"{n}.{k}"]).reshape(-1, 3).astype(np.float64)
rest = {n: get(n, "vertex_positions") for n in moves}; shaded = {n: get(n, "vertex_normals") for n in rest if f"{n}.vertex_normals" in params and len(params[f"{n}.vertex_normals"])}; got = {}
def turn(n, k):
    g, axis, about, degrees = turns[n]; a = np.radians(degrees * poses[k][g]); c, s = np.cos(a), np.sin(a)
    return (np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) if axis == 1 else np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])), about
for k in [int(x) for x in sys.argv[5:]]:
    for n, P in rest.items():
        R, about = turn(n, k); g, t = moves[n]
        params[f"{n}.vertex_positions"] = mi.Float((((P - big * about) @ R.T) + big * (about + poses[k][g] * t)).astype(np.float32).ravel())
    params.update()
    for n, N in shaded.items(): params[f"{n}.vertex_normals"] = mi.Float((N @ turn(n, k)[0].T).astype(np.float32).ravel())          # Mitsuba makes them anew when positions change
    params.update(); t0, halves = time.time(), [0., 0.]; many = max(2, spp // per)
    for i in range(many):
        halves[i % 2] = halves[i % 2] + np.nan_to_num(np.asarray(mi.render(scene, integrator=how, spp=per, seed=77000 + 100000 * k + i), np.float64)[..., :3], posinf=0., neginf=0.)
    a, b = halves[0] / ((many + 1) // 2), halves[1] / (many // 2); got[f"frame_{k}"], got[f"halves_{k}"] = ((a + b) / 2).astype(np.float32), np.stack((a, b)).astype(np.float32)
    B = lambda z: z[:z.shape[0] // 8 * 8].reshape(z.shape[0] // 8, 8, z.shape[1] // 8, 8, 3).mean((1, 3))
    print(f"{name}, pose {k}: {many * per} samples, mean {got[f'frame_{k}'].mean((0, 1))}, noise of blocks {100 * np.sqrt(((B(a) - B(b)) ** 2).mean()) / 2 / a.mean():.2f} %, {time.time() - t0:.1f} s", flush=True)
    np.savez(out, **got)
sys.stdout.flush(); os._exit(0)
