"""Independent surface-area quadrature when receiver-ray banks undersample the caustic."""

import json

import numpy as np
import torch

from capacity137 import CELL, HEIGHT, WIDTH, memory, norm, relative
from compose import D01, generator
from ports import DEVICE, DT, O, tensor
from run137 import OUT

NAMES = ("physical", "positive3", "positive5", "learned")
SEEDS = (1371403, 1371419)


def receivers(scene, seed):
    """Same fixed receiver IDs, independent stratified locations within each true chart."""
    c = scene.carrier
    ids = torch.nonzero(c.room.rect > 0).flatten()[::6]
    n = 4
    z = torch.arange(n, dtype=DT, device=DEVICE)
    uv = (torch.cartesian_prod(z, z)[None] +
          torch.rand((len(ids), n*n, 2), dtype=DT, device=DEVICE, generator=generator(seed))) / n
    pids = ids.repeat_interleave(n*n)
    return ids, c.surface(pids, *uv.reshape(-1, 2).T), c.room.PN[pids], n*n


def quadrature(scene, z, seed):
    """Cosine geometry integral on the same untessellated room and same FIX floor support."""
    c = scene.carrier
    ids, query, normal, n = receivers(scene, seed)
    v, u = torch.meshgrid(torch.arange(HEIGHT, device=DEVICE, dtype=DT),
                          torch.arange(WIDTH, device=DEVICE, dtype=DT), indexing="ij")
    jitter = torch.rand((HEIGHT*WIDTH, 2), dtype=DT, device=DEVICE, generator=generator(seed+1))
    p = O.G.uv_to_world(0, (u.ravel()+jitter[:, 0])*CELL, (v.ravel()+jitter[:, 1])*CELL)
    pid = c.room.locate(torch.zeros(len(p), device=DEVICE, dtype=torch.long), p)
    # Piecewise constant fine bridge and cell-average fields are integrated on identical subcell points.
    data = tensor(np.stack([z[key].reshape(-1, 3) for key in NAMES], 1)).reshape(len(p), -1)
    rows = []
    for i in range(0, len(query), 12):
        x, ni = query[i:i+12], normal[i:i+12]
        d = p[None] - x[:, None]
        length = torch.linalg.vector_norm(d, dim=2)
        w = d / length[..., None]
        c1 = (w * ni[:, None]).sum(2).clamp_min(0)
        c2 = (-w * c.room.PN[pid][None]).sum(2).clamp_min(0)
        origin = x[:, None].expand_as(d).reshape(-1, 3)
        ray = w.reshape(-1, 3)
        rigid = scene.pl.rigid
        hit, t, _ = scene.pl.dom.enter(rigid.to_local_p(origin), rigid.to_local_d(ray))
        hidden = hit & (t < length.ravel())
        for light in scene.lights:
            hidden |= O.sphere_t(origin, ray, tensor(light["pos"])) < length.ravel()
        wgt = c1*c2 * (~hidden.reshape(length.shape)) * CELL**2 / length.square()
        rows.append(wgt @ data)
    values = torch.cat(rows).reshape(len(ids), n, len(NAMES), 3).mean(1)
    return ids.cpu().numpy(), values.cpu().numpy()


def materialization(scene, fields):
    """Exercise the refined storage size and exact angular broadcasting at fixed points."""
    coeff = tensor(fields["positive5"].reshape(-1, 3), torch.float32)
    # Representative positive node values, replicated by exact angular-constant construction.
    select = torch.linspace(0, len(coeff) - 1, scene.carrier.n * 25, device=DEVICE).long()
    representative = coeff[select].reshape(scene.carrier.n, 25, 3)
    torch.cuda.reset_peak_memory_stats()
    dense = representative[:, None, :, None].expand(-1, 64, -1, 49, -1).contiguous()
    rng = generator(1371427)
    pid = torch.randint(scene.carrier.n, (8192,), generator=rng, device=DEVICE)
    bn = torch.randint(64, (len(pid),), generator=rng, device=DEVICE)
    uv = torch.rand((len(pid), 4), generator=rng, device=DEVICE, dtype=DT)
    from ports126 import stencil
    ix, weight = stencil(uv, (5, 5, 7, 7))
    si, ai = ix.div(49, rounding_mode="floor"), ix.remainder(49)
    full = (dense[pid[:, None], bn[:, None], si, ai] * weight[..., None]).sum(1)
    sx, sw = stencil(uv[:, :2], (5, 5))
    limited = (representative[pid[:, None], sx] * sw[..., None]).sum(1)
    error = float(torch.linalg.vector_norm(full-limited) / torch.linalg.vector_norm(full))
    assert error < 1e-8
    return dict(sampled_equivalence_l2=error, payload=dense.nbytes, memory=memory())


def main():
    z = dict(np.load(OUT / "capacity_fields.npz"))
    scene = D01("SPH", res=128)
    torch.cuda.reset_peak_memory_stats()
    ids, a = quadrature(scene, z, SEEDS[0])
    ids_b, b = quadrature(scene, z, SEEDS[1])
    assert np.array_equal(ids, ids_b)
    ref = (a[:, 0] + b[:, 0]) / 2
    mean = (a+b) / 2
    noise = norm(a[:, 0] - b[:, 0]) / (2 * norm(ref))
    result = dict(receiver_patches=len(ids), seeds=SEEDS, points_per_patch=16,
                  reference_noise=noise,
                  l2={k: relative(mean[:, i], ref) for i, k in enumerate(NAMES)}, quadrature_memory=memory(),
                  materialized_refinement=materialization(scene, z))
    (OUT / "flight_reference.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
