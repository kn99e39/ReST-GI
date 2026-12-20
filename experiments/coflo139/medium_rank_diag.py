"""WL139 B2c development diagnostic: rank of the sss medium's scattered entry-to-exit kernel at address level.

Physical medium walks (coflo.physical.tracing.medium_walk, the reference walk) from every boundary address (patch,
bin) of the sss sphere: unit flux enters at uniform points of the patch in directions uniform in the bin's projected
solid angle; exits are accumulated per exit address (patch, bin), scattered and ballistic separately, in two
independent halves. The SVD of the scattered kernel K [a_in, a_out] (per channel) against the half-to-half noise
gives the address-level rank the learned operator needs. Not evidence for any verdict.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

import mitsuba as mi  # noqa: E402

mi.set_variant("cuda_ad_rgb")
import drjit as dr  # noqa: E402

import scenes_b  # noqa: E402
from coflo.geometry.surfaces import SurfaceCarrier  # noqa: E402
from coflo.physical.interop import rng, to_dr3, to_torch3, to_torch_rgb  # noqa: E402
from coflo.physical.tracing import medium_spec_index, medium_walk  # noqa: E402


def kernel_half(fx, car, sphere_patches, per_address, seed, chunk_addresses=256):
    NB = car.NB
    addresses = (sphere_patches[:, None] * NB + torch.arange(NB, device="cuda")[None]).reshape(-1)
    A = len(addresses)
    index_of = torch.full((car.NP * NB,), -1, dtype=torch.long, device="cuda")
    index_of[addresses] = torch.arange(A, device="cuda")
    K = torch.zeros(2, A, A, 3, dtype=torch.float64, device="cuda")              # scattered, ballistic
    medium = medium_spec_index(fx)
    gen_t = torch.Generator(device="cuda").manual_seed(seed)
    for a0 in range(0, A, chunk_addresses):
        rows = torch.arange(a0, min(a0 + chunk_addresses, A), device="cuda")
        cell = addresses[rows].repeat_interleave(per_address)
        row = rows.repeat_interleave(per_address)
        q = torch.rand((len(cell), 4), generator=gen_t, dtype=torch.float64, device="cuda")
        point, _, w = car.rays(cell // NB, cell % NB, q)
        n = len(cell)
        gen = rng(n, seed * 7919 + a0)
        p_exit, w_exit, b, scattered = medium_walk(fx, to_dr3(point, mi.Point3f), to_dr3(-w), gen, mi.Bool(True))
        pe, we, bt = to_torch3(p_exit), to_torch3(w_exit), to_torch_rgb(b)
        sc = scattered.torch().bool()
        ok = (bt.sum(1) > 0) & torch.isfinite(bt).all(1)
        surface = torch.full((n,), medium, dtype=torch.long, device="cuda")
        patch, bins, _, _ = car.address(surface[ok], pe[ok], we[ok])
        out = index_of[patch * NB + bins]
        good = out >= 0
        kind = (~sc[ok]).long()
        flat = (kind[good] * A + row[ok][good]) * A + out[good]
        K.view(2 * A * A, 3).index_add_(0, flat, bt[ok][good] / per_address)
    return K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-address", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=139700)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fx = scenes_b.load("sss:0", resolution=64)
    car = SurfaceCarrier(fx.specs, device="cuda")
    medium = medium_spec_index(fx)
    sphere = torch.nonzero(car.patch_surface == medium)[:, 0]
    t0 = time.time()
    Ks = [kernel_half(fx, car, sphere, a.per_address, a.seed + 1000 * h) for h in range(2)]
    t1 = time.time()
    res = dict(patches=int(len(sphere)), addresses=int(len(sphere) * car.NB), per_address_per_half=a.per_address,
               seed=a.seed, seconds=t1 - t0, medium=fx.medium)
    S, Bl = (Ks[0][0] + Ks[1][0]) / 2, (Ks[0][1] + Ks[1][1]) / 2
    res["albedo_scattered"] = (S.sum(1).mean(0)).tolist()
    res["albedo_ballistic"] = (Bl.sum(1).mean(0)).tolist()
    noise = (Ks[0][0] - Ks[1][0]) / 2                      # noise of the mean kernel S (per entry)
    ranks = [1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 1024]
    res["svd"] = {}
    for c in range(3):
        M = S[..., c]
        sv = torch.linalg.svdvals(M)
        e = (sv ** 2).cumsum(0) / (sv ** 2).sum()
        noise_fro = float(torch.linalg.norm(noise[..., c]) / torch.linalg.norm(M))
        U, sv2, Vh = torch.linalg.svd(M)
        rows = {}
        for r in ranks:
            approx = (U[:, :r] * sv2[:r]) @ Vh[:r]
            rows[r] = dict(energy=float(e[r - 1]), rel_residual=float(torch.linalg.norm(M - approx) / torch.linalg.norm(M)))
        res["svd"]["RGB"[c]] = dict(noise_rel=noise_fro, ranks=rows)
        print("RGB"[c], "noise", round(noise_fro, 4), {r: round(v["rel_residual"], 4) for r, v in rows.items()}, flush=True)
    json.dump(res, open(out / "medium_rank_diag.json", "w"), indent=1)
    torch.save(dict(S=S.float().cpu(), B=Bl.float().cpu(), noise=noise.float().cpu()), out / "medium_kernel_sss0.pt")
    print(json.dumps({k: v for k, v in res.items() if k != "svd"}), flush=True)


if __name__ == "__main__":
    main()
