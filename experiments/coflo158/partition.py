"""partition.py out.png [canopy]: the patches of the Spaceship as its camera sees them (COFLO158_BUDGET), a colour each, their borders dark; beside it the whole scene from above and aside, since most of the backdrop is not in the picture.
Without ``canopy`` the glass is left out, so that the cabin's patches are seen."""
import sys
from ship import *                                                      # noqa: F401,F403
from PIL import Image
from coflo.physical.scene_kernel import KernelScene
s = Ship("canopy" in sys.argv); s.place(path_of(0)); k = KernelScene(s.adapter, s.carrier); W, H, FINE = 1280, 720, 2
eye, ahead, right, up = (np.asarray(x, np.float64).reshape(3) for x in s.adapter.pinhole())


def seen(eye, ahead, right, up):
    x, y = np.meshgrid((np.arange(W * FINE) + .5) / (W * FINE) * 2 - 1, 1 - (np.arange(H * FINE) + .5) / (H * FINE) * 2)
    d = ahead + x[..., None] * right + y[..., None] * up; d = (d / np.linalg.norm(d, axis=2, keepdims=True)).reshape(-1, 3)
    out = []
    for part in np.array_split(d, 8):
        q = torch.tensor(part, dtype=torch.float32, device="cuda").contiguous(); out.append(k.addressed(torch.tensor(eye, dtype=torch.float32, device="cuda").expand(len(q), 3).contiguous(), q)[0].cpu().numpy())
    p = np.concatenate(out).reshape(H * FINE, W * FINE)
    colour = np.random.default_rng(3).uniform(.35, .95, (s.carrier.NP + 1, 3)); colour[-1] = .1
    x = colour[p]; edge = np.zeros(p.shape, bool); edge[1:] |= p[1:] != p[:-1]; edge[:, 1:] |= p[:, 1:] != p[:, :-1]; x[edge] *= .25
    return x.reshape(H, FINE, W, FINE, 3).mean((1, 3)), len(np.unique(p[p >= 0]))


far = np.array([55., 50., 60.]); way = -far / np.linalg.norm(far); r = np.cross(way, [0, 1, 0]); r /= np.linalg.norm(r); u = np.cross(r, way)
(a, n), (b, m) = seen(eye, ahead, right, up), seen(far, way, r * .75, u * .75 * H / W)
Image.fromarray((255 * np.concatenate((a, np.ones((H, 12, 3)), b), 1)).astype(np.uint8)).save(sys.argv[1])
on = np.isin(s.carrier.patch_surface.cpu().numpy(), [i for i, x in enumerate(s.carrier.specs) if x.shape_id.startswith("Backdrop")])
print(f"budget {BUDGET}: {s.carrier.NP} patches, {on.sum()} on the backdrop; {n} in the camera's picture, {m} in the view from above"); os._exit(0)
