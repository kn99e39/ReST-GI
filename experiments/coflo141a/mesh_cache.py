"""WL141A: read a Mitsuba scene once (scalar variant) and keep the mesh arrays the carrier sees, with texture coordinates.

    python mesh_cache.py OUT.npz SCENE.xml

The scene file is not edited. Vertices are in the world, as Mitsuba loads them. Per mesh shape: V, F, optional N
(vertex normals as Mitsuba reports them) and UV (vertex texture coordinates, when the file has them), the two-sided
flag of the BSDF, and the emitter flag. The sensor and film are kept for the transport checks.
"""
import sys, time
from pathlib import Path
import numpy as np
import mitsuba as mi

mi.set_variant("scalar_rgb")


def main(out, path):
    t0 = time.time()
    scene = mi.load_file(path)
    data = dict(path=np.array(str(path)), ids=[], emitters=[])
    for shape in scene.shapes():
        p = mi.traverse(shape)
        if "vertex_positions" not in p.keys():
            continue
        sid = shape.id()
        if shape.is_emitter():
            data["emitters"].append(sid)
        data["ids"].append(sid)
        V = np.array(p["vertex_positions"], np.float64).reshape(-1, 3)
        data[f"V|{sid}"] = V
        data[f"F|{sid}"] = np.array(p["faces"], np.int64).reshape(-1, 3)
        if shape.has_vertex_normals():
            data[f"N|{sid}"] = np.array(p["vertex_normals"], np.float64).reshape(-1, 3)
        if "vertex_texcoords" in p.keys():
            try:
                raw = np.array(p["vertex_texcoords"])
            except ValueError:                                  # a mesh without texture coordinates gives no flat array
                raw = np.zeros(0)
            if raw.dtype != object and raw.size == 2 * len(V) and raw.size:
                data[f"UV|{sid}"] = raw.astype(np.float64).reshape(-1, 2)
        flags = int(shape.bsdf().flags())
        data[f"two|{sid}"] = np.array(bool(flags & int(mi.BSDFFlags.BackSide)) and not bool(flags & int(mi.BSDFFlags.Transmission)))
        data[f"emit|{sid}"] = np.array(bool(shape.is_emitter()))
    data["ids"], data["emitters"] = np.array(data["ids"]), np.array(data["emitters"])
    if len(scene.sensors()):
        sensor = scene.sensors()[0]
        sp = mi.traverse(sensor)
        data["sensor_to_world"] = np.array(sensor.world_transform().matrix, np.float64).reshape(4, 4)
        data["sensor_fov"] = np.array(float(sp["x_fov"]) if "x_fov" in sp.keys() else 0.0)
        data["film"] = np.array(list(sensor.film().crop_size()))
    np.savez_compressed(out, **data)
    with_uv = sum(1 for s in data["ids"] if f"UV|{s}" in data)
    print("shapes", len(data["ids"]), "with uv", with_uv, "triangles", sum(len(data[f"F|{s}"]) for s in data["ids"]),
          "seconds %.1f" % (time.time() - t0))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
