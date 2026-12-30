"""cut.py original|pillars|floor [charts of]: the carrier of one of the three Spaceship scenes on the partition of WL141B, in results/spaceship/three/<scene>/spaceship_carrier.pt. The sizes of the patches: those of the kept carrier (budget 256) for what
the original has, and the patch size of the protocol for the pillars. charts of: another of the three, whose charts of the same meshes are taken over (the ship's take minutes)."""
import json, math, os, sys, time
from pathlib import Path
which, of, fine = sys.argv[1], sys.argv[1], float(sys.argv[2])      # a trial: floor and backdrop in patches ``fine`` times smaller
import coflo, mitsuba as mi, numpy as np, torch                         # noqa: F401
mi.set_variant("cuda_ad_rgb")
R = Path("C:/Projects/ReST-GI"); O = R / "results/spaceship/three"
sys.path[:0] = [str(R / "experiments/coflo140"), str(R / "experiments/coflo158")]
import scenes, ship as S
from coflo.geometry import surfaces
from coflo.geometry.surfaces import SurfaceCarrier
torch.cuda.set_per_process_memory_fraction(.75)
FILES = dict(original="datasets/Spaceship/scene.xml", pillars="datasets/SpaceshipPillars/scene_pillars.xml", floor="datasets/SpaceshipPillars/scene_pillars_floor.xml")
now = time.time(); say = lambda *a: print(f"[{time.time() - now:6.1f}]", *a, flush=True)
P = scenes.protocol(R / "experiments/coflo140/atlas_spaceship_glass.json")
what = torch.load(S.PARTS / "spaceship_glass" / "spaceship_carrier.pt", map_location="cpu", weights_only=False)["what"]
sizes = {n: max(size * 4, P["patch_size"]) if size > P["patch_size"] else size for n, size in zip(what["shapes"], what["sizes"])}
sizes = {n: v / fine if n.startswith("Backdrop") else v for n, v in sizes.items()}
P.update(out=str(O / f"{which}_fine{fine:g}"), surface_budget=None, sizes=sizes)
scenes.SCENES["spaceship"] = dict(path=str(R / FILES[which]), resolution=(640, 360))
adapter = scenes.adapter(P, mi)
say(len(adapter.specs), "surfaces, code of", Path(coflo.__file__).parent)
made = surfaces.AtlasChart
kept = {}
if of:
    old = torch.load(O / of / "spaceship_carrier.pt", map_location="cuda", weights_only=False)["carrier"]
    for x in adapter.specs:
        if x.kind == "mesh" and x.shape_id in old.index:
            i = old.index[x.shape_id]; y = old.specs[i]
            if (x.patch_size, x.two_sided, x.atlas) == (y.patch_size, y.two_sided, y.atlas) and np.array_equal(np.asarray(x.to_world), np.asarray(y.to_world)) and np.array_equal(x.mesh.vertices, y.mesh.vertices) and np.array_equal(x.mesh.faces, y.mesh.faces):
                kept[id(x.mesh)] = old._charts[i][0]
    say("taken over:", len(kept), "charts of", of)
class Kind(type):
    def __instancecheck__(cls, x): return isinstance(x, made)
class Told(metaclass=Kind):
    def __new__(cls, mesh, *a, **k):
        if id(mesh) in kept: return kept[id(mesh)]
        t = time.time(); c = made(mesh, *a, **k); say("chart of", len(mesh.faces), "triangles:", c.G, "patches, %.1f s" % (time.time() - t)); return c
def build():
    surfaces.AtlasChart = Told
    try: return SurfaceCarrier(adapter.specs, device="cuda")
    finally: surfaces.AtlasChart = made
car = scenes.kept_carrier(P, adapter, build)
n = np.bincount(car.patch_surface.cpu().numpy(), minlength=len(car.specs))
say(which, car.NP, "patches;", {s.shape_id: int(k) for s, k in zip(car.specs, n) if s.shape_id.startswith(("Pillar", "Backdrop"))}, "| most on one:", int(n.max()), "| identity", car.identity[:16], "| torch %.1f GB at most" % (torch.cuda.max_memory_reserved() / 2 ** 30))
sys.stdout.flush(); os._exit(0)
