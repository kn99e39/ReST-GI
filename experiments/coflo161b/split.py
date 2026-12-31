"""split.py: trial scenes: the floor slab of the Spaceship scenes in two closed meshes, a square of 12.2 m in its middle (Backdrop_In) and the rest, so that the middle can have patches of its own size. The surface is the same to the bit of the obj file."""
import re
from pathlib import Path
R = Path("C:/Projects/ReST-GI"); O = R / "results/coflo162/split"; Y0, Y1, W, H = -0.009273, 0.036265, 30.4515, 6.1
def write(name, quads):
    V, F = [], []
    for q in quads: n = len(V); V += q; F += [(n + 1, n + 2, n + 3), (n + 1, n + 3, n + 4)]
    (O / name).write_text("".join("v %.6f %.6f %.6f\n" % v for v in V) + "".join("f %d %d %d\n" % f for f in F))
def flat(x0, x1, z0, z1, up): q = [(x0, Y1 if up else Y0, z0), (x0, Y1 if up else Y0, z1), (x1, Y1 if up else Y0, z1), (x1, Y1 if up else Y0, z0)]; return q if up else q[::-1]
def walls(h, out):                                                  # the four sides of a square of half width h, seen from outside (out) or from inside
    c = [(-h, -h), (h, -h), (h, h), (-h, h)]; r = []
    for (x0, z0), (x1, z1) in zip(c, c[1:] + c[:1]): q = [(x0, Y0, z0), (x0, Y1, z0), (x1, Y1, z1), (x1, Y0, z1)]; r.append(q if out else q[::-1])
    return r
write("in.obj", [flat(-H, H, -H, H, True), flat(-H, H, -H, H, False)] + walls(H, True))
ring = [(-W, W, -W, -H), (-W, W, H, W), (-W, -H, -H, H), (H, W, -H, H)]
# (corners of the ring's pieces meet in the middle of an edge: along x at z = -H and H; so these edges are cut there)
pieces = [(-W, -H, -W, -H), (-H, H, -W, -H), (H, W, -W, -H), (-W, -H, H, W), (-H, H, H, W), (H, W, H, W), (-W, -H, -H, H), (H, W, -H, H)]
sides = []
for a, b in ((-W, -H), (-H, H), (H, W)): sides += [[(a, Y0, -W), (a, Y1, -W), (b, Y1, -W), (b, Y0, -W)], [(b, Y0, W), (b, Y1, W), (a, Y1, W), (a, Y0, W)], [(-W, Y0, b), (-W, Y1, b), (-W, Y1, a), (-W, Y0, a)], [(W, Y0, a), (W, Y1, a), (W, Y1, b), (W, Y0, b)]]
write("out.obj", [flat(*p, up) for p in pieces for up in (True, False)] + sides + walls(H, False))
for name in ("pillars", "floor", "original"):
    src = R / ("datasets/Spaceship/scene.xml" if name == "original" else "datasets/SpaceshipPillars/scene_pillars" + ("_floor" if name == "floor" else "") + ".xml"); s = src.read_text(encoding="utf8")
    s = re.sub(r'value="(\.\./Spaceship/)?(models|textures)/', lambda m: f'value="{R.as_posix()}/datasets/Spaceship/{m[2]}/', s)
    m = re.search(r'<shape type="obj" id="Backdrop_0001">.*?</shape>', s, re.S); a = m[0]; old = f"{R.as_posix()}/datasets/Spaceship/models/Mesh050.obj"; assert a.count(old) == 1
    s = s.replace(a, a.replace(old, (O / "out.obj").as_posix()) + "\n" + a.replace(old, (O / "in.obj").as_posix()).replace("Backdrop_0001", "Backdrop_In")); (O / f"{name}.xml").write_text(s, encoding="utf8"); print(name, s.count("Backdrop_In"), "written")
