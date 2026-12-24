"""Where the node kernel's error on a ball comes from: number of walks, colour channel, distribution of entry directions."""
import math, os, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_coflo_mesh_domain import *
from coflo.geometry.surfaces import SurfaceCarrier
from coflo.physical.interop import index_torch
from coflo.physical.optical_scene import OpticalSceneAdapter
from coflo.training.medium_training import train_node_kernel
from coflo.transport.field import FunctionalField
from coflo.transport.medium import medium_operator
V, F, _ = ball(96, 49)
path = os.path.join(tempfile.mkdtemp(), "b.ply")
isolated_scene(V, F).shapes()[0].write_ply(path)
scene = mi.load_dict({"type": "scene", "sensor": {"type": "perspective"}, "b": {"type": "ply", "filename": path, "face_normals": True, "bsdf": {"type": "null"}}})
sigma, albedo = (40., 25., 15.), (.95, .8, .4)
a = OpticalSceneAdapter(scene, .3, media=dict(b=dict(sigma=sigma, albedo=albedo)))
car, n = SurfaceCarrier(a.specs, device="cuda"), 1 << 21
kernels = {w: train_node_kernel(a, car, 0, walks=w << 20, seed=1) for w in (4, 24)}
for light in ("from outside", "uniform over entry directions"):
    g = torch.Generator(device="cuda").manual_seed(3)
    if light == "from outside":
        o, d = inward(n, 31)
    else:
        q = torch.rand((n, 4), generator=g, dtype=DT, device="cuda")
        p, _, w = car.rays(torch.randint(car.NP, (n,), generator=g, device="cuda"), torch.randint(car.NB, (n,), generator=g, device="cuda"), q)
        o, d = p + w * .01, -w
    si = scene.ray_intersect(mi.Ray3f(to_dr3(o, mi.Point3f), to_dr3(d)))
    dr.eval(si)
    p, ok = to_torch3(si.p), si.is_valid().torch().bool()
    flux = (p / R + 1.) ** 2 * ok[:, None]
    surface, e = torch.zeros(n, dtype=torch.long, device="cuda"), FunctionalField(car, 7, 7)
    pa, ba, q, _ = car.address(surface, p, -d, index_torch(si.prim_index))
    e.add(pa, ba, q, flux)
    want = []
    for k in range(2):
        f, led = FunctionalField(car, 5, 11), {}
        x, w, b, sc = medium_walk(a, si.p, to_dr3(d), rng(n, 5 + k), si.is_valid(), led)
        weight = to_torch_rgb(b) * sc.torch().bool()[:, None]                   # the scattered part alone
        on = weight.sum(1) > 0
        pa, ba, q, _ = car.address(surface[on], to_torch3(x)[on], to_torch3(w)[on], index_torch(led["prim"])[on])
        f.add(pa, ba, q, flux[on] * weight[on])
        want.append(f.values.view(car.NP, car.NB, 25, 121, 3).double())
    for walks, kernel in kernels.items():
        got = FunctionalField(car, 5, 11)
        medium_operator(car, 0, kernel, np.eye(4), list(sigma))(e, got, adapter=a, launches=1, packets=1, seed=3, terms=("scattered",))
        A = got.values.view(car.NP, car.NB, 25, 121, 3).double()
        row = []
        for dims in ((1, 3), (2, 3)):
            x, y, z = A.sum(dims), want[0].sum(dims), want[1].sum(dims)
            row.append([round(math.sqrt(max(float(((x - y) * (x - z))[..., c].sum() / (y * z)[..., c].sum()), 0.)), 4) for c in range(3)])
        print(f"{light:30s} {walks:3d} M walks  position {row[0]}  direction {row[1]}", flush=True)
sys.stdout.flush()
os._exit(0)
