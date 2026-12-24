"""WL141 E4: read the unchanged LR3 scene once (scalar variant) and keep its mesh arrays and its camera.

    python lr3_cache.py OUT.npz [scene.xml]

The scene file is not edited. Vertices are in the world, as Mitsuba loads them.
"""
import sys, time
from pathlib import Path
import numpy as np
import mitsuba as mi

mi.set_variant("scalar_rgb")
out = Path(sys.argv[1])
path = sys.argv[2] if len(sys.argv) > 2 else str(Path.home() / "TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml")
t0 = time.time()
scene = mi.load_file(path)
data = dict(path=np.array(path), ids=[])
for shape in scene.shapes():
    p = mi.traverse(shape)
    if "vertex_positions" not in p.keys() or shape.is_emitter():
        continue
    sid = shape.id()
    data["ids"].append(sid)
    data[f"V|{sid}"] = np.array(p["vertex_positions"], np.float64).reshape(-1, 3)
    data[f"F|{sid}"] = np.array(p["faces"], np.int64).reshape(-1, 3)
    if shape.has_vertex_normals():
        data[f"N|{sid}"] = np.array(p["vertex_normals"], np.float64).reshape(-1, 3)
    flags = int(shape.bsdf().flags())
    data[f"two|{sid}"] = np.array(bool(flags & int(mi.BSDFFlags.BackSide)) and not bool(flags & int(mi.BSDFFlags.Transmission)))
data["ids"] = np.array(data["ids"])
sensor = scene.sensors()[0]
sp = mi.traverse(sensor)
data["sensor_to_world"] = np.array(sensor.world_transform().matrix, np.float64).reshape(4, 4)
data["sensor_fov"] = np.array(float(sp["x_fov"]) if "x_fov" in sp.keys() else 0.0)
data["film"] = np.array(list(sensor.film().crop_size()))
data["emitters"] = np.array([s.id() for s in scene.shapes() if s.is_emitter()])
np.savez_compressed(out, **data)
print("shapes", len(data["ids"]), "fov", float(data["sensor_fov"]), "film", data["film"], "seconds %.1f" % (time.time() - t0))
