"""same_filter.py: WL155, addendum: the OptiX denoiser on images that have the reference's pixel filter.

    python same_filter.py make images.npz full=net.pt                              (on the device) frames 0, 16, 32 of 48
    python same_filter.py compare images.npz denoised.npz reference.npz out.json   (on the host) images.npz through a denoiser that keeps the names

The camera's pixel filter is a box, that of the reference a tent. A denoiser keeps the filter of what it is given, while the Reconstructor was trained to give the tent. So here the samples of a pixel also lie as the tent
weighs them: every sample counts alike and belongs to one pixel, which leaves the noise of neighbouring pixels independent. The box is made in the same way, to see that such images are as good as the camera's own (whose
points on the emitters are stratified over the samples of a pixel; here they are not).

Every sample is a pixel of an image of FINE x FINE sub-pixels with one sample each: one such image for every sample of a pixel and for every fourth pixel, for the tents of pixels that lie two apart do not overlap."""

import copy
import json
import sys

import numpy as np

SPPS, FRAMES = (1, 2, 4), (0, 16, 32)


def make(out, nets):
    import dining                                                       # first (experiments/coflo150)
    import torch
    from data import FINE, tent
    from frame import N, gathered, made, to                             # (experiments/coflo152)

    from coflo.rendering.reconstructor import Reconstructor

    nets = {n: Reconstructor(p) for n, p in nets.items()}
    (room, r), pics, L = made(False), {}, N * FINE
    fine = copy.copy(room.adapter)
    fine.resolution = (L, L)                                            # (the same sensor)
    gathered(room, r, 48)
    row, col = (x.reshape(-1) for x in torch.meshgrid(torch.arange(N, device="cuda"), torch.arange(N, device="cuda"), indexing="ij"))
    ways = dict(box=lambda u: u - .5, tent=lambda u: torch.where(u < .5, (2 * u).sqrt() - 1, 1 - (2 - 2 * u).sqrt()))
    net = torch.tensor([[0, 0], [2, 2], [1, 3], [3, 1]], device="cuda")     # (the first points of Sobol's sequence, in quarters: stratified by rows, by columns and by quadrants)
    for k in FRAMES:
        for j in (k - 1, k):
            to(room, j, 48), r.update()
        for spp in SPPS:
            for n in ("none", *nets):
                pics[f"{n}, {spp}|{k}"] = r.image(spp, 1000, reconstructor=nets.get(n))[0].view(N, N, 3)
        clean = sum(r.image(1, 700 + j, adapter=fine)[0].double() for j in range(16)).view(L, L, 3) / 16
        pics[f"clean box|{k}"], pics[f"clean tent|{k}"] = clean.view(N, FINE, N, FINE, 3).mean((1, 3)), tent(clean)
        rng = torch.Generator("cuda").manual_seed(155 + k)
        cell = net[None] ^ torch.randint(0, 4, (N * N, 1, 2), generator=rng, device="cuda")
        at = (cell + torch.rand((N * N, 4, 2), generator=rng, device="cuda", dtype=torch.float64)) / 4
        got = {n: torch.zeros(N * N, 4, 3, device="cuda", dtype=torch.float64) for n in ways}
        for s in range(4):
            for c in range(4):
                x, mine = r.image(1, 5000 + 97 * k + 4 * s + c, adapter=fine)[0], (row % 2) * 2 + col % 2 == c
                for n, way in ways.items():
                    y, z = (((p[mine] + .5 + way(at[mine, s, i])) * FINE).floor().long() for i, p in enumerate((row, col)))
                    y, z = (torch.where(v < 0, -1 - v, torch.where(v >= L, 2 * L - 1 - v, v)) for v in (y, z))              # (mirrored at the image's border)
                    got[n][mine, s] = x[y * L + z].double()
        for n, v in got.items():
            for spp in SPPS:
                pics[f"{n}, {spp}|{k}"] = v[:, :spp].mean(1).view(N, N, 3)
        print("frame", k, {n: round(float(v.mean()), 4) for n, v in pics.items() if n.endswith(f"|{k}")}, flush=True)
    pics["NRC 64 (for the time alone)|0"] = pics["none, 4|0"]           # (the name by which results/state_numbers/denoise.py takes its time)
    np.savez(out, **{n: v.float().cpu().numpy() for n, v in pics.items()})
    dining.end()


def compare(images, denoised, reference, table):
    I, D, M = np.load(images), np.load(denoised), np.load(reference)

    def srgb(x):
        x = np.clip(x.astype(np.float64), 0, 1)
        return np.where(x <= .0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)

    psnr = lambda x, y: float(-10 * np.log10(np.mean((srgb(x) - srgb(y)) ** 2)))
    ref = {k: M[f"frame_{i}"] for i, k in enumerate(FRAMES)}
    mean = lambda f: float(np.mean([f(k) for k in FRAMES]))
    rows = [dict(image=f"clean {n}", reference=mean(lambda k: psnr(I[f"clean {n}|{k}"], ref[k]))) for n in ("box", "tent")]
    for spp in SPPS:
        for name, Z, n, own in (("the camera's box", I, "none", "box"), ("box, made so", I, "box", "box"), ("tent, made so", I, "tent", "tent"), ("the camera's box, OptiX", D, "none", "box"), ("box, made so, OptiX", D, "box", "box"),
                                ("tent, made so, OptiX", D, "tent", "tent"), ("Reconstructor", I, "full", "tent")):
            rows.append(dict(image=name, spp=spp, reference=mean(lambda k: psnr(Z[f"{n}, {spp}|{k}"], ref[k])), each=[psnr(Z[f"{n}, {spp}|{k}"], ref[k]) for k in FRAMES],
                             own_without_noise=mean(lambda k: psnr(Z[f"{n}, {spp}|{k}"], I[f"clean {own}|{k}"]))))
    for r in rows:
        print({k: [round(x, 2) for x in v] if k == "each" else round(v, 2) if isinstance(v, float) else v for k, v in r.items()})
    json.dump(rows, open(table, "w"), indent=1)


if __name__ == "__main__":
    what, rest = sys.argv[1], sys.argv[2:]
    make(rest[0], dict(a.split("=", 1) for a in rest[1:])) if what == "make" else compare(*rest)
