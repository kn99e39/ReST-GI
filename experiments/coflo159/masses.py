"""masses.py: the integrals of the hat nodes over the patches (SurfaceCarrier.node_mass) that the maps of the chains ask of every patch, made once and kept with the carrier (they hang on the shapes alone; minutes for three million triangles)"""
from lego import *                                                      # noqa: F401,F403
from coflo.transport import delta_chains as D
s = Lego(); car = s.carrier
for size in sorted({5, 7, *((1 << k) + 1 for k in range(D.COARSEST, D.FINEST + 1))}):
    t = time.time(); m, c = car.node_mass(size), car.node_centroid(size); torch.cuda.synchronize(); say(size, None if m is None else tuple(m.shape), f"{time.time() - t:.1f} s")
for k in ("_mesh_address",): car.__dict__.pop(k, None)
torch.save(car, KEPT / "carrier.part"); os.replace(KEPT / "carrier.part", KEPT / "carrier.pt"); say("kept"); os._exit(0)
