"""inspect_scene.py: what the Dining Room consists of, from its files alone (no GPU): shapes, triangles, areas, places"""
import re, sys
from pathlib import Path
import numpy as np
folder = Path(sys.argv[1]); text = (folder / "scene.xml").read_text(encoding="utf8")
rows = []
for m in re.finditer(r'<shape type="(\w+)"(?: id="([^"]*)")?>(.*?)</shape>', text, re.S):
    kind, name, body = m.groups(); matrix = np.array([float(v) for v in re.search(r'matrix value="([^"]*)"', body)[1].split()]).reshape(4, 4); ref = re.search(r'<ref id="([^"]*)"', body); ref = ref[1] if ref else "?"
    if kind == "obj":
        V, F = [], []
        for line in (folder / re.search(r'filename" value="([^"]*)"', body)[1]).open():
            if line.startswith("v "): V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                k = [int(x.split("/")[0]) for x in line.split()[1:]]; F += [[k[0], k[i], k[i + 1]] for i in range(1, len(k) - 1)]
        V, F = np.array(V), np.array(F) - 1
    else:
        V, F = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float), np.array([[0, 1, 2], [0, 2, 3]])
    V = V @ matrix[:3, :3].T + matrix[:3, 3]; t = V[F]; area = .5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()
    rows.append((name, ref, kind, len(F), area, V.min(0), V.max(0), "face_normals" in body))
print(f"{len(rows)} shapes, {sum(r[3] for r in rows):,} triangles, {sum(r[4] for r in rows):.1f} square units")
for r in sorted(rows, key=lambda r: -r[4]):
    print(f"{r[0]:22s} {r[1]:20s} {r[2]:9s} {r[3]:7,d} triangles {r[4]:8.3f} area  {np.round(r[5], 2)} to {np.round(r[6], 2)}{'  flat' if r[7] else ''}")
print(re.search(r'<emitter.*?</emitter>', text, re.S)[0])
