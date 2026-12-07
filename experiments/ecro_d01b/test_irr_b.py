"""WL119B unit test (pre-freeze): the vectorised src_b.ObjGeo.irradiance equals the per-sample loop it replaced (exactly when the batch
is one light sample; statistically otherwise), on the sphere and the lens.
  python test_irr_b.py   -> prints max relative deviations, exit 1 on failure"""
import math, sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa: E402
import common_b as CB  # noqa: E402
import lens_b as LB  # noqa: E402
import src_b as SB  # noqa: E402


def irr_loop(G, level, k, lights, p, n, cell, n_l, gen, bl=1):
    """The pre-vectorisation implementation (one light sample per iteration); with bl > 1 the random numbers are drawn in the batch
    layout of the vectorised version ([m, P] cosines, then [m, P] azimuths per batch) and consumed row by row."""
    fr = G.frames(level)[cell]
    nsb = C.NB * k * k; nc = G.ncell(level)
    npts_cell = torch.bincount(cell, minlength=nc).double()
    out = torch.zeros(len(lights), nc * nsb, dtype=torch.float64, device=G.dev)
    for li, l in enumerate(lights):
        cl = torch.as_tensor(l['pos'], dtype=torch.float64, device=G.dev); Lr = float(l['L'][0])
        d = cl - p; dist = d.norm(dim=1); ax = d / dist[:, None]
        cmax = torch.sqrt(torch.clamp(1 - (C.R_LIGHT / dist) ** 2, min=0))
        pdf = 1.0 / (2 * math.pi * (1 - cmax))
        hx = torch.where((ax[:, 0].abs() < 0.9)[:, None], torch.tensor([1.0, 0, 0], dtype=torch.float64, device=G.dev),
                         torch.tensor([0.0, 1, 0], dtype=torch.float64, device=G.dev))
        e1 = torch.cross(ax, hx, dim=1); e1 = e1 / e1.norm(dim=1, keepdim=True); e2 = torch.cross(ax, e1, dim=1)
        done = 0
        while done < n_l:
            m = min(bl, n_l - done)
            U1 = torch.rand(m, len(p), generator=gen, device=G.dev, dtype=torch.float64)
            U2 = torch.rand(m, len(p), generator=gen, device=G.dev, dtype=torch.float64)
            for j in range(m):
                ct = 1 - U1[j] * (1 - cmax)
                st = torch.sqrt(torch.clamp(1 - ct * ct, min=0)); ph = 2 * math.pi * U2[j]
                w = ax * ct[:, None] + e1 * (st * torch.cos(ph))[:, None] + e2 * (st * torch.sin(ph))[:, None]
                cs = (w * n).sum(1)
                val = torch.where(cs > 1e-6, Lr * cs / pdf, torch.zeros_like(cs))
                b, s = G.bin_sub(w, fr, k)
                out[li].index_add_(0, cell * nsb + b * k * k + s, val)
            done += m
    return (out / (npts_cell.repeat_interleave(nsb)[None] * n_l)).view(len(lights), nc, nsb)


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ok = True
    lights = C.c2_lights(160)[:3] + [C.FIX_LIGHT]
    for name, obj in (('sph', C.sphere_cfg('diel', C.FIX_SPHERE_C)), ('lens', CB.lens_cfg('diel', LB.LENS_C))):
        G = SB.ObjGeo(obj, dev)
        for (level, k) in ((1, 1), (2, 2)):
            g = torch.Generator(device=dev).manual_seed(5)
            p, n, cell = G.sample_cells(level, 8, g)
            # (a) batch of one light sample: identical random stream -> exact equality
            saved = SB.IRR_CHUNK; SB.IRR_CHUNK = 1
            ga = torch.Generator(device=dev).manual_seed(77); gb = torch.Generator(device=dev).manual_seed(77)
            A = G.irradiance(level, k, lights, 0, 6, ga, pts=(p, n, cell)); B = irr_loop(G, level, k, lights, p, n, cell, 6, gb)
            SB.IRR_CHUNK = saved
            ex = float((A - B).abs().max() / B.abs().max())
            # (b) batches of 4 light samples (10 = 4 + 4 + 2) against the row-by-row loop on the same random layout: exact up to the
            # summation order of index_add_
            saved = SB.IRR_CHUNK; SB.IRR_CHUNK = 4 * len(p)
            ga = torch.Generator(device=dev).manual_seed(78); gb = torch.Generator(device=dev).manual_seed(78)
            A = G.irradiance(level, k, lights, 0, 10, ga, pts=(p, n, cell)); B = irr_loop(G, level, k, lights, p, n, cell, 10, gb, bl=4)
            SB.IRR_CHUNK = saved
            eb = float((A - B).abs().max() / B.abs().max())
            print(f'{name} level {level} k {k}: exact batch 1 {ex:.2e}  exact batch 4 {eb:.2e}', flush=True)
            ok &= ex < 1e-12 and eb < 1e-12
    print('PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
