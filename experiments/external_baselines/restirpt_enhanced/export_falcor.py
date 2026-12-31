"""export_falcor.py: a scene of the benchmark for Falcor 9 (ReSTIR PT Enhanced), read from what Mitsuba has loaded. CPU only.

    python export_falcor.py C:/Projects/Baseline_Benchmark <scene ..>        -> media_falcor/<scene>/: <n>.vertices (position, vertex normal, texture coordinates: eight float32), <n>.indices, env.exr, scene.json; scene.pyscene builds it

Materials by the reader of the benchmark's own exporter (C:/Projects/NRC_Scenes/Scenes/export_parts.py: material()), which was checked against Mitsuba; in Falcor they are MitsubaMaterial (falcor_materials.patch). Parts that move are written about the point they
turn around. Triangles are wound so that their front is the side of their vertex normals. The environment is put on Falcor's texel places from Mitsuba's bilinear map, at twice its resolution, in world directions."""
import json, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import mitsuba as mi
import numpy as np
mi.set_variant("scalar_rgb")
sys.path.insert(0, "C:/Projects/Baseline_Benchmark/src_lr3/Scenes")          # (the copy that also reads the index of a plastic and pictures)
from export_parts import material

root = Path(sys.argv[1]); C = json.loads((root / "conditions.json").read_text())


def camera(text):
    c = {q[0]: np.array([float(x) for x in q[1:]]) for q in (l.split() for l in text.splitlines()) if q[0] in ("eye", "right", "up", "forward")}; f = c["forward"] / np.linalg.norm(c["forward"])
    return dict(position=c["eye"].tolist(), target=(c["eye"] + f).tolist(), up=(c["up"] / np.linalg.norm(c["up"])).tolist(), tan_x=float(np.linalg.norm(c["right"]) / np.linalg.norm(c["forward"])), tan_y=float(np.linalg.norm(c["up"]) / np.linalg.norm(c["forward"])))


for name in sys.argv[2:]:
    S = C["scenes"][name]; out = root / "media_falcor" / name; out.mkdir(parents=True, exist_ok=True); w, h = S["size"]; scene = mi.load_file(S["xml"], resx=w, resy=h); text = (root / "media/own" / S["media"] / "scene.txt").read_text()
    moves, turns = {}, {}
    for q in (l.split() for l in text.splitlines()):
        if q[0] == "move": moves.setdefault(q[1], []).append([int(q[2]), [float(x) for x in q[3:6]], [float(x) for x in q[6:9]]])
        if q[0] == "turn": turns[q[1]] = [int(q[2]), int(q[3]), [float(x) for x in q[4:7]], float(q[7])]
    root_ = ET.parse(S["xml"]).getroot(); files = {b.get("id"): next((e.get("value") for e in b.iter("string") if e.get("name") == "filename"), None) for b in root_.findall("bsdf")}
    pictures = {x.get("id"): str(Path(S["xml"]).parent / files[x.find("ref").get("id")]) for x in root_.findall("shape") if x.find("ref") is not None and files.get(x.find("ref").get("id"))}
    ship = S["family"] == "ship"; parts, lost = [], 0
    for i, s in enumerate(scene.shapes()):
        sid = s.id(); m = material(s, {}, {}, pictures); mesh = s if s.is_mesh() else None
        if mesh is None:                                                                        # a rectangle: two triangles, as its corners stand
            M = np.array(mi.traverse(s)["to_world"].matrix, float).reshape(4, 4); q = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float); V = q @ M[:3, :3].T + M[:3, 3]; n = np.cross(M[:3, 0], M[:3, 1]); assert "Rectangle" in str(type(s)) or "Rectangle" in str(s), str(s)[:80]
            N = np.tile(n / np.linalg.norm(n), (4, 1)); U = (q[:, :2] + 1) / 2; F = np.array([[0, 1, 2], [0, 2, 3]])
        else:
            p = mi.traverse(mesh); V = np.array(p["vertex_positions"], float).reshape(-1, 3); F = np.array(p["faces"], int).reshape(-1, 3); g = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
            N = np.array(p["vertex_normals"], float).reshape(-1, 3) if "vertex_normals" in p and len(p["vertex_normals"]) else None; U = np.array(p["vertex_texcoords"], float).reshape(-1, 2) if "vertex_texcoords" in p and len(p["vertex_texcoords"]) else None
            if N is None: V, N, U, F = V[F].reshape(-1, 3), np.repeat(g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-30), 3, 0), U[F].reshape(-1, 2) if U is not None else None, np.arange(3 * len(F)).reshape(-1, 3)
        U = np.zeros((len(V), 2)) if U is None else U; g = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); back = (g * N[F].sum(1)).sum(1) < 0
        if any(np.array(m["emission"]) > 0): assert not back.any() or back.all(), f"{sid}: a light whose normals disagree"; back[:] = False          # (Mitsuba's lights shine to the side of the winding)
        q = V.astype(np.float32); same = lambda i, j: (q[F[:, i]] == q[F[:, j]]).all(1); keep = ~(same(0, 1) | same(1, 2) | same(0, 2)); lost += int((~keep).sum()); F, back = F[keep], back[keep]          # triangles of no area: Falcor's importer refuses the whole mesh
        F = np.where(back[:, None], F[:, [0, 2, 1]], F); moving = (mesh is not None and not sid.startswith(("Backdrop", "Pillar"))) if ship else sid in moves; turn = (next(iter(turns.values())) if ship else turns.get(sid)) if moving else None; pivot = np.array(turn[2]) if turn else np.zeros(3)
        if m["tex"]:
            q = mi.traverse(s.bsdf()); A = np.array(q[next(k for k in q.keys() if k.endswith("to_uv"))].matrix, float); A = A if A.shape == (3, 3) else A[[0, 1, 3]][:, [0, 1, 3]]; m["picture"] = str(m["tex"]).replace("\\", "/"); U = (np.concatenate([U, np.ones((len(U), 1))], 1) @ A.T)[:, :2]
        assert m["kd"] is not None, sid
        np.concatenate([V - pivot, N, U], 1).astype("<f4").tofile(out / f"{i}.vertices"); F.astype("<u4").tofile(out / f"{i}.indices")          # (v as Mitsuba has it: Falcor's pictures lie the same way)
        parts.append(dict(file=str(i), name=sid or f"part_{i}", material={k: v for k, v in m.items() if k != "tex"}, moves=(next(iter(moves.values())) if ship else moves[sid]) if moving else [], turn=turn, vertices=len(V), triangles=len(F), flipped=int(back.sum())))
    assert sum(bool(p["moves"]) for p in parts) == len(moves), "not the parts that the benchmark moves"
    env = scene.environment(); W, H = (4096, 2048) if "EnvironmentMap" in str(type(env)) + str(env) else (16, 8)
    if env is None: x = None
    elif W == 16: x = np.tile(np.array(mi.traverse(env)["radiance.value"], float).ravel(), (H, W, 1)) if np.size(mi.traverse(env)["radiance.value"]) == 3 else np.full((H, W, 3), float(np.ravel(mi.traverse(env)["radiance.value"])[0]))
    else:
        raw = np.fromfile(root / "media/own" / S["media"] / "env.bin", np.uint8); head = raw[:8].view("<i4"); ew, eh = int(head[0]), int(head[1]); E = raw[8:8 + ew * eh * 16].view("<f4").reshape(eh, ew, 4)[..., :3].astype(float)
        q = next(l.split() for l in text.splitlines() if l.startswith("env_to_world")); R = np.array([float(v) for v in q[1:]]).reshape(3, 3); u, v = (np.arange(W) + .5) / W, (np.arange(H) + .5) / H; phi, th = np.pi * (2 * u - 1), np.pi * v
        d = np.stack([np.sin(th)[:, None] * np.sin(phi)[None], np.repeat(np.cos(th)[:, None], W, 1), -np.sin(th)[:, None] * np.cos(phi)[None]], 2); l = d @ R          # world -> the map's own frame: rows of env_to_world times world (Dining.hlsl, EnvEval)
        X = (np.arctan2(l[..., 0], -l[..., 2]) / (2 * np.pi) % 1) * ew - .5; X = np.where(X < 0, X + ew, X); Y = np.arccos(np.clip(l[..., 1], -1, 1)) / np.pi * (eh - 1); a, b = np.minimum(X.astype(int), ew - 1), np.minimum(Y.astype(int), eh - 2); fx, fy = (X - a)[..., None], (Y - b)[..., None]; a1 = (a + 1) % ew
        x = (E[b, a] * (1 - fx) + E[b, a1] * fx) * (1 - fy) + (E[b + 1, a] * (1 - fx) + E[b + 1, a1] * fx) * fy
        s0 = np.sin(np.pi * np.arange(eh) / (eh - 1))[:, None, None]; print("light of the environment, new over old", (x * np.sin(th)[:, None, None]).sum() / W / H / ((E * s0).sum() / ew / (eh - 1)), "brightest", x.max(), E.max())
    if x is not None: mi.Bitmap(x.astype(np.float32)).write(str(out / "env.exr"))
    (out / "scene.json").write_text(json.dumps(dict(size=[w, h], cameras={c: camera((root / "media" / c / S["media"] / "scene.txt").read_text()) for c in ("own", "c1")}, family=S["family"], parts=parts), indent=1))
    print(name, len(parts), "parts,", sum(p["triangles"] for p in parts), "triangles,", sum(p["flipped"] for p in parts), "turned to their normals,", lost, "of no area left out,", sum(bool(p["moves"]) for p in parts), "move, lights:", [p["name"] for p in parts if any(np.array(p["material"]["emission"]) > 0)], flush=True)
