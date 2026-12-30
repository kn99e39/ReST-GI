"""partition.py out_folder: the patches of the Lego scene as its camera sees them at rest (patch size 0.2, atlas with separate faces, the carrier of worklog 144): a colour each, their borders dark, whole and in details; beside them the scene
path traced, and in the details the 5 x 5 nodes a patch on which a state holds the light that leaves."""
import sys
from lego import *                                                      # noqa: F401,F403
from PIL import Image, ImageDraw, ImageFont
from coflo.physical.scene_kernel import KernelScene
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); s = Lego(); s.place(path_of(0), mitsuba=True); car, k = s.carrier, KernelScene(s.adapter, s.carrier)
FONT = lambda n: ImageFont.truetype("arial.ttf", n); eye, ahead, right, up = (np.asarray(x, np.float64).reshape(3) for x in s.adapter.pinhole())
colour = np.random.default_rng(5).uniform(.35, .95, (car.NP + 1, 3)); colour[-1] = .08; size = car.patch_area.double().sqrt().cpu().numpy(); surface = car.patch_surface.cpu().numpy(); names = [x.shape_id for x in car.specs]


def seen(x0, y0, x1, y1, W, H):
    """(patch, place on it (u, v)) [H, W] of the part x0 .. x1, y0 .. y1 of the picture (0 .. 1, from the upper left corner)."""
    x, y = np.meshgrid((x0 + (x1 - x0) * (np.arange(W) + .5) / W) * 2 - 1, 1 - (y0 + (y1 - y0) * (np.arange(H) + .5) / H) * 2)
    d = ahead + x[..., None] * right + y[..., None] * up; d = (d / np.linalg.norm(d, axis=2, keepdims=True)).reshape(-1, 3); p, q = [], []
    for part in np.array_split(d, max(1, len(d) >> 19)):
        w = torch.tensor(part, dtype=torch.float32, device="cuda").contiguous(); a = k.addressed(torch.tensor(eye, dtype=torch.float32, device="cuda").expand(len(w), 3).contiguous(), w); p.append(a[0].cpu().numpy()); q.append(a[2][:, :2].float().cpu().numpy())
    return np.concatenate(p).reshape(H, W), np.concatenate(q).reshape(H, W, 2)


def drawn(p, q, nodes=False, by=None):
    x = colour[p].copy() if by is None else by[p]
    edge = np.zeros(p.shape, bool); edge[1:] |= p[1:] != p[:-1]; edge[:, 1:] |= p[:, 1:] != p[:, :-1]
    if nodes:                                                           # lines through the nodes: u, v = 0, 1/4, .. 1
        cell = np.floor(q * 4).astype(int); line = np.zeros(p.shape, bool); line[1:] |= (cell[1:] != cell[:-1]).any(-1); line[:, 1:] |= (cell[:, 1:] != cell[:, :-1]).any(-1); x[line & ~edge & (p >= 0)] *= .72
    x[edge] *= .12; return x


FINE, N = 2, 1024
small = lambda x: x.reshape(x.shape[0] // FINE, FINE, x.shape[1] // FINE, FINE, 3).mean((1, 3)); shown = lambda v: np.where((v := np.clip(v, 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055)
traced = shown(references()[0]); box = (.12, .05, .92, .72)
p, q = seen(*box, int(1280 * FINE), int(1072 * FINE)); np.savez_compressed(out / "seen.npz", patch=p[::2, ::2]); Image.fromarray((255 * small(drawn(p, q))).astype(np.uint8)).save(out / "whole.png")
crop = lambda b, W, H: np.asarray(Image.fromarray((255 * traced).astype(np.uint8)).crop(tuple(int(512 * v) for v in b)).resize((W, H), Image.LANCZOS)); Image.fromarray(crop(box, 1280, 1072)).save(out / "traced.png")
for name, b in dict(bucket=(.53, .06, .82, .24), cab=(.25, .19, .47, .33), body=(.42, .30, .64, .51), base=(.42, .52, .72, .71)).items():
    W, H = 900, int(900 * (b[3] - b[1]) / (b[2] - b[0]) / FINE) * FINE; pp, qq = seen(*b, W * FINE, H * FINE); Image.fromarray((255 * small(drawn(pp, qq, True))).astype(np.uint8)).save(out / f"{name}.png"); Image.fromarray(crop(b, W, H)).save(out / f"{name}_traced.png"); print(name, "patches seen", len(np.unique(pp[pp >= 0])), flush=True)
ids, count = np.unique(p[p >= 0], return_counts=True); print(f"{car.NP} patches, {len(ids)} in the picture")
for i, n in enumerate(names): on = surface == i; v = size[on]; print(f"{n:14s} {on.sum():5d} patches, {np.isin(ids, np.nonzero(on)[0]).sum():4d} seen; size (root of the area): median {np.median(v):.4f}, 10 % {np.quantile(v, .1):.4f}, 90 % {np.quantile(v, .9):.4f}, largest {v.max():.4f}")
ch = car._charts[s.spec["yellow"]][0]; print("yellow: triangles a patch, median", int(ch.p_cnt.float().median()), "most", int(ch.p_cnt.max())); os._exit(0)
