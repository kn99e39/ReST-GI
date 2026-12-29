"""small_rooms.py out.npz: two other scenes with an environment, no generator: the test room of tests/test_coflo_scene_kernel.py under a map with a sun and under one colour, and the development room of worklog 140 (one colour, and a lamp on the ceiling);
each by both ways to find the sky. Images of 1 and 4 samples (8 and 4 of them) and one of 1,024."""
import gc, os, sys, tempfile, time
from pathlib import Path
import coflo                                                                    # noqa: F401
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments" / "coflo140")]
import mitsuba as mi, numpy as np, torch                                        # noqa: E402
torch.cuda.set_per_process_memory_fraction(.6)
import scenes                                                                   # noqa: E402
from tests.test_coflo_scene_kernel import made                                  # noqa: E402
from tests.test_coflo_sky_map import heaven                                     # noqa: E402
from coflo.geometry.surfaces import SurfaceCarrier                              # noqa: E402
from coflo.physical.mesh_scene import MaterialGroups, MeshSceneAdapter          # noqa: E402
from coflo.physical.response_sampling import point_response                     # noqa: E402
from coflo.rendering.first_hit import FirstHitRenderer                          # noqa: E402
from coflo.training import global_training as GT                                # noqa: E402
from coflo.transport.generator import response_features                         # noqa: E402
from coflo.transport.operator import AngularCompiler, SpatialWeights            # noqa: E402

T = mi.ScalarTransform4f
view = dict(type="perspective", fov=52, to_world=T.look_at(origin=[3.4, -3.8, 2.3], target=[0, 0, .5], up=[0, 0, 1]), film=dict(type="hdrfilm", width=384, height=256, rfilter=dict(type="box")), sampler=dict(type="independent"))


def room(name):
    if name == "devroom":
        ad = MeshSceneAdapter(scenes._devroom(mi, 384, 256), .25, mesh=dict(partition="atlas"))
        return ad, SurfaceCarrier(ad.specs, device="cuda")
    sky = dict(sky=heaven()) if "sun" in name else {}
    return made(tempfile.mkdtemp(), sky="constant" if "colour" in name else "envmap", more=dict(sensor=view, **sky), patch=.25)[1:]


out = {}
for name in ("test room, a map with a sun", "test room, one colour", "devroom"):
    t = time.time()
    ad, car = room(name)
    groups = MaterialGroups(ad, car)
    reps, K, features = groups.representatives(per_group=1, seed=7), {}, {}
    for g in sorted(reps):
        p, q, scale = reps[g][0]
        K[g] = AngularCompiler(car.nz, car.nphi, 7, 11).compile([point_response(ad, car, p, q, scale, seed=7 + g)], 256, seed=7 + 31 * g)
        features[g] = response_features(K[g])
    spatial = SpatialWeights(car, 7, 5, groups.group_scale, per_node=64, seed=8)
    local = GT.patch_response_features(car, groups.group_scale, K, features), ((0., 0., 0.), 3.)
    W, H = ad.resolution
    for way in (None, "points"):
        r = FirstHitRenderer(ad, car, K, spatial, None, local, sky=way)
        for _ in range(64):                                                     # (what stands is gathered over 64 builds)
            r.update()
        many = lambda spp, seed: r.image(spp, seed, reconstructor=None)[0].float().cpu().numpy().reshape(H, W, 3)
        k = f"{name}, {way or 'none'}"
        out[k + ", 1"], out[k + ", 4"], out[k + ", many"] = np.stack([many(1, 900 + j) for j in range(8)]), np.stack([many(4, 700 + j) for j in range(4)]), sum(many(32, 100 + j) for j in range(32)) / 32
        print(k, car.NP, "patches, kernels", r.tracer is not None, "maps", getattr(r.points, "sky", None) is not None, f"mean {out[k + ', many'].mean():.5f}, {time.time() - t:.0f} s", flush=True)
        del r
        gc.collect(), torch.cuda.empty_cache()
np.savez(sys.argv[1], **out)
sys.stdout.flush()
os._exit(0)
