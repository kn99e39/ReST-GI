"""camera_film.py dining|ship out.npz [network.pt]: the camera moves as well (it pans by 12 pixels to either side and glides sideways, 48 frames, a loop; up to 1.6 pixels a frame), the things move as in the other films: 4 samples with other random numbers at every frame, 4 samples with
the same ones at every frame, and the same states without the camera's noise (4 x 4 places of a pixel, 4 samples each, the pixel filter of the Reconstructor's targets). With the same numbers the error could stand still on the screen while the picture passes under it."""
import copy, math, os, sys
from pathlib import Path
import numpy as np
import torch
what, out = sys.argv[1], Path(sys.argv[2]); HERE = Path(__file__).resolve().parent; FINE = 4
if what == "dining":
    sys.path[:0] = [str(HERE.parent / "coflo155a")]
    from default import made, to
    room, r = made("default"); adapter, place = room.adapter, lambda k: to(room, k % 48, 48)
else:
    sys.path[:0] = [str(HERE.parent / "coflo158")]
    import ship as S
    s = S.Ship(True).compile(); d = s.canopy(); s.place(S.path_of(0), mitsuba=True); r = s.renderer(s.learned(), medium=d, chains=dict(count=1 << 20), reconstructor=sys.argv[3]); adapter, place = s.adapter, lambda k: s.place(S.path_of(k % 48))
import mitsuba as mi
size = adapter.resolution if isinstance(adapter.resolution, (tuple, list)) else (adapter.resolution,) * 2; W, H = (int(v) for v in size); eye, ahead, right, up = (np.asarray(x, np.float64).reshape(3) for x in adapter.pinhole())
wide = float(np.linalg.norm(right)); fov, side = math.degrees(2 * math.atan(wide)), right / wide; upward = up / np.linalg.norm(up)
far = float(torch.median(r._camera(r._view(1, 1, reconstructor=r.reconstructor), r.chains).start()[1]["point"].norm(dim=1)) if False else np.linalg.norm(np.asarray(r.carrier.rays(torch.arange(r.carrier.NP, device="cuda"), torch.zeros(r.carrier.NP, dtype=torch.long, device="cuda"), torch.full((r.carrier.NP, 4), .5, dtype=torch.float64, device="cuda"))[0].median(0).values.cpu()) - eye))


def view_of(k):
    a = 2 * math.pi * k / 48; turn = 12 * math.sin(a) * 2 * wide / W; at = eye + side * (.012 * far * math.sin(a + .9)) + upward * (.004 * far * math.cos(a)); way = ahead + side * turn
    v = copy.copy(adapter); film = dict(type="hdrfilm", width=W, height=H, rfilter=dict(type="box"), pixel_format="rgb")
    v.sensor = mi.load_dict(dict(type="perspective", fov=fov, fov_axis="x", near_clip=.01, far_clip=1000., to_world=mi.ScalarTransform4f.look_at(origin=at.tolist(), target=(at + way).tolist(), up=upward.tolist()), film=film)); v.resolution = (W, H); return v


def tent(x):
    k = torch.arange(-FINE, FINE, device=x.device); w = (1 - (k + .5).abs() / FINE).to(x.dtype)
    for _ in range(2):
        n = x.shape[0] // FINE; at = torch.arange(n, device=x.device)[:, None] * FINE + FINE // 2 + k; v = w * ((at >= 0) & (at < n * FINE)); x = torch.einsum("pk,pkwc->pwc", v / v.sum(1, keepdim=True), x[at.clamp(0, n * FINE - 1)]).transpose(0, 1)
    return x


shown = lambda x: (255 * torch.where((y := x.clamp(0, 1)) <= .0031308, 12.92 * y, 1.055 * y.clamp_min(.0031308) ** (1 / 2.4) - .055)).float().cpu().numpy(); films = dict(other=[], same=[], clean=[])
for k in range(-24, 0): place(k); r.update()
for k in range(48):
    place(k); r.update(); v = view_of(k); fine = copy.copy(v); fine.resolution = (W * FINE, H * FINE)
    films["other"].append(shown(r.image(4, 7000 + k, adapter=v)[0].view(H, W, 3))); films["same"].append(shown(r.image(4, 7000, adapter=v)[0].view(H, W, 3)))
    films["clean"].append(shown(tent((sum(r.image(1, 50000 + 8 * k + j, adapter=fine, reconstructor=None)[0].float() for j in range(4)) / 4).view(H * FINE, W * FINE, 3))))
np.savez(out, **{n: np.stack(x).astype(np.float32) for n, x in films.items()}); print("done", what, (W, H), flush=True); os._exit(0)
