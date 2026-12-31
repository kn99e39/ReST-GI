"""reference.py: path tracing by Mitsuba for one scene, camera and motion: two independent halves for every frame asked, and the guides of the denoiser.

    python reference.py C:/Projects/Baseline_Benchmark <scene> <own|c1> <dev|m1|m2> <samples of a half> <frame ..>         -> references/<scene>_<camera>_<motion>/frame_<k>.npz: halves [2, H, W, 3], albedo, normal [H, W, 3]

The scene's own file, materials, light and pixel filter (tent). Path, no Russian roulette in the Dining Room (max_depth 8), the integrator's own (from depth 5 on) in the ships (max_depth 65). Parts are placed as the benchmark's programs place them (scene.txt); vertex normals are turned
with the parts and never made anew. A finished frame is kept, so the script can be started again. Launches of 64 samples. Dr.Jit's AtomicReduceLocal is off: with it float32 sums are wrong on the RTX 5080. Guides: 1,024 samples, albedo cut to [0, 1].
With 0 samples: only the guides, guides_<k>.npz (for the films, whose frames have no reference)."""
import json, os, sys, time
from pathlib import Path
import mitsuba as mi
import numpy as np
mi.set_variant("cuda_ad_rgb")
import drjit as dr
dr.set_flag(dr.JitFlag.AtomicReduceLocal, False)
from mitsuba import ScalarTransform4f as T

root, name, cam, motion, half = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]); C = json.loads((root / "conditions.json").read_text()); S = C["scenes"][name]; w, h = S["size"]; PER = 64
poses = np.loadtxt(root / "poses" / f"{S['family']}_{motion}.txt")[C["warm"]:]; out = root / "references" / f"{name}_{cam}_{motion}"; out.mkdir(parents=True, exist_ok=True)
scene = mi.load_file(S["xml"], resx=w, resy=h); path = mi.load_dict(dict(type="path", max_depth=S["depth"], **(dict(rr_depth=1000) if name == "dining" else {}))); aov = mi.load_dict(dict(type="aov", aovs="albedo:albedo,nn:sh_normal")); params = mi.traverse(scene)
key = next(k for k in params.keys() if k.endswith("to_world") and "sensor" in k.lower() or k.endswith("PerspectiveCamera.to_world")); params[key] = mi.Transform4f(np.array(S["camera_motion"][cam]) @ np.array(scene.sensors()[0].world_transform().matrix, dtype=np.float64).reshape(4, 4) if cam != "own" else np.array(scene.sensors()[0].world_transform().matrix, dtype=np.float64).reshape(4, 4)); params.update()
moves, turns = {}, {}
for line in open(root / "media" / cam / S["media"] / "scene.txt"):
    q = line.split()
    if q[0] == "move": moves.setdefault(q[1], []).append((int(q[2]), np.array([float(x) for x in q[3:6]]), np.array([float(x) for x in q[6:9]])))
    if q[0] == "turn": turns[q[1]] = int(q[2]), int(q[3]), np.array([float(x) for x in q[4:7]]), float(q[7])
if S["family"] == "ship":                                                 # (Mitsuba numbers shapes without a name anew at every start; all but floor, backdrop and pillars are the ship, which moves as one)
    m, t = next(iter(moves.values())), next(iter(turns.values())); ship = [k[:-17] for k in params.keys() if k.endswith(".vertex_positions") and not k.startswith(("Backdrop", "Pillar"))]; assert len(ship) == len(moves), (len(ship), len(moves)); moves, turns = dict.fromkeys(ship, m), dict.fromkeys(ship, t)
get = lambda n, k: np.array(params[f"{n}.{k}"]).reshape(-1, 3).astype(np.float64)
rest = {n: get(n, "vertex_positions") for n in moves}; shaded = {n: get(n, "vertex_normals") for n in rest if f"{n}.vertex_normals" in params and len(params[f"{n}.vertex_normals"])}


def turn(n, x):
    if n not in turns: return np.eye(3), np.zeros(3)
    g, axis, about, degrees = turns[n]; a = np.radians(degrees * x[g]); c, s = np.cos(a), np.sin(a); return (np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) if axis == 1 else np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])), about


def place(x):
    for n, P in rest.items():
        R, about = turn(n, x); params[f"{n}.vertex_positions"] = mi.Float(((P - about) @ R.T + about + sum(a + x[g] * (b - a) for g, a, b in moves[n])).astype(np.float32).ravel())
    params.update()
    for n, N in shaded.items(): params[f"{n}.vertex_normals"] = mi.Float((N @ turn(n, x)[0].T).astype(np.float32).ravel())
    params.update()


def mean(integrator, spp, seed, channels=slice(0, 3)):
    total = 0.
    for i in range(spp // PER): total = total + np.nan_to_num(np.asarray(mi.render(scene, integrator=integrator, spp=PER, seed=seed + i), np.float64)[..., channels], posinf=0., neginf=0.)
    return total / (spp // PER)


for k in [int(x) for x in sys.argv[6:]]:
    f = out / f"frame_{k:02d}.npz"
    if f.exists(): continue
    t0 = time.time(); place(poses[k]); g = mean(aov, 1024, 5_000_000 + 1000 * k, slice(-6, None))
    if not half: np.savez(out / f"guides_{k:02d}.npz", albedo=g[..., :3].clip(0, 1).astype(np.float32), normal=g[..., 3:].astype(np.float32)); continue
    halves = np.stack([mean(path, half, 10_000_000 * (j + 1) + 100_000 * k) for j in range(2)]); a, b = halves
    B = lambda z: z[:h // 8 * 8, :w // 8 * 8].reshape(h // 8, 8, w // 8, 8, 3).mean((1, 3)); np.savez(str(f) + ".part.npz", halves=halves.astype(np.float32), albedo=g[..., :3].clip(0, 1).astype(np.float32), normal=g[..., 3:].astype(np.float32), samples=half); os.replace(str(f) + ".part.npz", f)
    print(f"{time.strftime('%T')} {name} {cam} {motion} frame {k}: 2 x {half} samples, light {halves.mean():.5f}, noise of the mean: pixels {100 * np.sqrt(((a - b) ** 2).mean()) / 2 / a.mean():.2f} %, blocks {100 * np.sqrt(((B(a) - B(b)) ** 2).mean()) / 2 / a.mean():.2f} %, longest normal {np.linalg.norm(g[..., 3:], axis=2).max():.4f}, {time.time() - t0:.1f} s", flush=True)
sys.stdout.flush(); os._exit(0)
