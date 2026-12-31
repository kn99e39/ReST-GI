"""Where the moved objects of LR3 cut into others: the edges of a group's triangles as segments against the triangles of the rest (standing shapes, or another group)."""
import sys, tempfile; sys.path.insert(0, "."); from scene import *
import drjit as dr
s = Scene("lr3"); G = MOVES["lr3"]["groups"]; R_ = MOVES["lr3"]["ranges"]; shapes = {x.id(): x for x in s.adapter.mitsuba_scene.shapes()}; T = tempfile.mkdtemp(); of = {n: g for g, d in G.items() for n in d["shapes"]}; geo = {}
for n, x in shapes.items():
    if x.is_mesh():
        x.write_ply(f"{T}/{n}.ply"); p = mi.traverse(x); v = np.array(p["vertex_positions"]).reshape(-1, 3); f = np.array(p["faces"]).reshape(-1, 3); e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0); geo[n] = v[e]
world = lambda names: mi.load_dict(dict(type="scene", **{n: dict(type="ply", filename=f"{T}/{n}.ply") for n in names if n in geo}))
def cuts(names, scene, M):
    e = np.concatenate([geo[n] for n in names if n in geo]); e = e @ M[:3, :3].T + M[:3, 3]; a, b = e[:, 0], e[:, 1]; k = 1e-4; o, d = a + k * (b - a), (1 - 2 * k) * (b - a)
    return int(np.array(scene.ray_test(mi.Ray3f(mi.Point3f(*o.T.astype(np.float32)), mi.Vector3f(*d.T.astype(np.float32)), mi.Float(1.), mi.Float(0.), []))).sum()), len(e)
def pose(g, shift, turn=0.): return s.poses({g: (list(shift), turn)})[G[g]["shapes"][0]]
standing = [n for n in geo if n not in of]; W = world(standing)
def line(label, rows): print(label, " ".join(f"{k}:{v}" for k, v in rows), flush=True)
base = {g: cuts(d["shapes"], W, np.eye(4)) for g, d in G.items()}; print("edges that meet standing shapes at rest", base)
line("vase x against what stands", [(round(x, 2), cuts(G["vase"]["shapes"], W, pose("vase", [x, 0, 0]))[0]) for x in np.linspace(-1.2, .35, 32)])
line("sofa z against what stands", [(round(z, 2), cuts(G["sofa"]["shapes"], W, pose("sofa", [0, 0, z]))[0]) for z in np.linspace(-.45, .1, 12)])
line("table (x, z, turn) against what stands", [((x, z, t), cuts(G["table"]["shapes"], W, pose("table", [x, 0, z], t))[0]) for x in (-.6, 0., .6) for z in (-.5, 0.) for t in (-45., 0., 45.)])
line("picture (x, y) against what stands", [((x, y), cuts(G["picture"]["shapes"], W, pose("picture", [x, y, 0]))[0]) for x in (-.3, -.15, 0., .15, .3) for y in (-.2, 0., .2)])
line("plant (x, z) against what stands", [((x, z), cuts(G["plant"]["shapes"], W, pose("plant", [x, 0, z]))[0]) for x in (-.25, -.12, 0., .12, .25) for z in (-.35, -.2, -.1, 0.)])
S = world(G["sofa"]["shapes"])                                          # (relative to the sofa: a shift of the sofa is the opposite one of the other)
def against_sofa(g, shift, turn, sz): M = pose(g, shift, turn).copy(); M[2, 3] -= sz; return cuts(G[g]["shapes"], S, M)[0]
for t in (0., 15., 30., 45.): line(f"table turned {t:.0f}, z 0, against the sofa at z", [(round(z, 2), against_sofa("table", [0, 0, 0], t, z)) for z in np.linspace(-.45, .1, 12)])
line("plant (x, z) against the sofa at 0", [((x, z), against_sofa("plant", [x, 0, z], 0., 0.)) for x in (-.25, 0., .12, .25) for z in (-.35, -.2, 0.)])
line("plant (x, z) against the sofa at .1", [((x, z), against_sofa("plant", [x, 0, z], 0., .1)) for x in (0., .25) for z in (-.35, -.2, 0.)])
line("plant (x, z) against the sofa at -.45", [((x, z), against_sofa("plant", [x, 0, z], 0., -.45)) for x in (0., .25) for z in (-.35, -.2, 0.)])
gen = np.random.default_rng(1); bad = 0; n = 400
for _ in range(n):
    u = {g: {k: gen.uniform(*r) for k, r in d.items()} for g, d in R_.items()}; at = lambda g: ([u[g].get(a, 0.) for a in "xyz"], u[g].get("turn", 0.))
    bad += against_sofa("table", *at("table"), u["sofa"]["z"]) > 0
print(f"table and sofa cut into each other in {bad} of {n} drawn placements"); sys.stdout.flush(); os._exit(0)
