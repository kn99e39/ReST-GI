"""WL139C: attribution of the residual SSS patch-boundary and within-patch artifacts (diagnostic, not a production path).

Composes, with the Phase D seeds of one sss configuration (the camera records equal those of WL139B main):
  C0, C1, C2   WL139 / v2 product / physical medium at every application (as experiments/coflo139b/compose139b.py)
  P            physical light-traced outgoing states on the same lattice: q = b1, Y2 = b2, Yh = b3..b5, b6
and reads every medium-boundary state at the camera's first hits (x1) with three readouts of the same moments:
  L  production lumped-mass readout (FunctionalField.radiance)
  K  consistent-mass readout: exact inverse of the 1-D hat mass matrix along each of the four lattice axes, then the
     same hat basis (reproduces any multilinear field exactly)
  U  address-uniform readout (address total only)
It also writes per-pixel address maps of the x1 records (modal patch / ring / sector and their counts per pixel).

The coflo package is imported from a frozen export of 70c51f37 (COFLO_FROZEN), because the working tree carries
uncommitted WL140 edits.

  python experiments/coflo139c/attrib139c.py selftest
  python experiments/coflo139c/attrib139c.py run OUT [view=sss:0] [halves=0,1] [launches=] [packets=] [spp=]
                                                  [p_launches=] [p_packets=] [arms=C0,C1,C2,P]
"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FROZEN = os.environ.get("COFLO_FROZEN", str(ROOT / "results/coflo139c/frozen_coflo_70c51f37"))
sys.path.insert(0, FROZEN)
import coflo                                                            # noqa: E402  (frozen package first)
sys.path.insert(1, str(ROOT / "experiments/coflo139b"))
import numpy as np                                                      # noqa: E402
import compose139b as CB                                                # noqa: E402  (sets paths and the Mitsuba variant)
import torch                                                            # noqa: E402
from coflo.physical.interop import release_device_memory               # noqa: E402
from coflo.rendering.transport_camera import TransportCamera            # noqa: E402
from coflo.training import medium_training as MT                        # noqa: E402
from coflo.training.global_training import global_incident              # noqa: E402
from coflo.training.targets import probe_states                         # noqa: E402
from coflo.transport.compose import _couple, _source                    # noqa: E402
from coflo.transport.field import FunctionalField                       # noqa: E402
from coflo.transport.lattice import HatLattice                          # noqa: E402
from coflo.transport.medium import AtomMediumOperator                   # noqa: E402
from coflo.transport.operator import apply_response                     # noqa: E402

D, PC = CB.D, CB.PC
MEMLOG = os.environ.get("MEMLOG") == "1"


_T = [time.time()]


def mem(tag):
    """Stage memory probe (MEMLOG=1): allocated now, the peak and the seconds since the previous probe."""
    if MEMLOG:
        torch.cuda.synchronize()
        print(json.dumps(dict(mem=tag, now_gb=round(torch.cuda.memory_allocated() / 1e9, 2),
                              peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                              seconds=round(time.time() - _T[0], 1))), flush=True)
        torch.cuda.reset_peak_memory_stats()
        _T[0] = time.time()


# ------------------------------------------------------------------ readouts of the stored moments
def mass_inverse(n, dtype=torch.float64, device="cpu"):
    """Inverse of the 1-D hat mass matrix M_ij = int phi_i phi_j on [0, 1] with n nodes."""
    h = 1.0 / (n - 1)
    m = torch.zeros(n, n, dtype=dtype)
    for i in range(n):
        m[i, i] = h / 3 if i in (0, n - 1) else 2 * h / 3
        if i + 1 < n:
            m[i, i + 1] = m[i + 1, i] = h / 6
    return torch.linalg.inv(m).to(device)


def node_volume(sizes, dtype=torch.float64, device="cpu"):
    axes = []
    for n in sizes:
        a = torch.full((n,), 1 / (n - 1), dtype=dtype)
        a[0] *= .5
        a[-1] *= .5
        axes.append(a)
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).prod(-1).to(device)      # [s, s, a, a]


def consistent_values(values, sizes, chunk=2048, out=None):
    """Moments m -> vol * (M^-1 m) per address, so the lumped evaluator returns sum_i c_i phi_i (the L2 projection).
    out=values transforms in place (chunks are independent addresses)."""
    dev = values.device
    inv = [mass_inverse(n, device=dev) for n in sizes]
    vol = node_volume(sizes, device=dev)
    per = int(np.prod(sizes))
    cells = values.shape[0] // per
    out = torch.empty_like(values) if out is None else out
    v = values.view(cells, *sizes, 3)
    o = out.view(cells, *sizes, 3)
    for c0 in range(0, cells, chunk):
        x = v[c0:c0 + chunk].to(torch.float64)
        x = torch.einsum("ia,naBCDk->niBCDk", inv[0], x)
        x = torch.einsum("jb,nAbCDk->nAjCDk", inv[1], x)
        x = torch.einsum("pc,nABcDk->nABpDk", inv[2], x)
        x = torch.einsum("qd,nABCdk->nABCqk", inv[3], x)
        o[c0:c0 + chunk] = (x * vol[None, ..., None]).to(values.dtype)
    return out


def uniform_values(values, sizes, chunk=8192, out=None):
    """Moments -> address total spread with the node volumes (the lumped evaluator then returns the address mean).
    out=values transforms in place."""
    per = int(np.prod(sizes))
    vol = node_volume(sizes, device=values.device).reshape(-1)
    v = values.view(-1, per, 3)
    out = torch.empty_like(values) if out is None else out
    o = out.view(-1, per, 3)
    for c0 in range(0, v.shape[0], chunk):
        o[c0:c0 + chunk] = (v[c0:c0 + chunk].sum(1, keepdim=True).to(torch.float64) * vol[None, :, None]).to(values.dtype)
    return out


def selftest():
    """Consistent readout on an analytic multilinear field; lumped edge bias; uniform = address mean."""
    torch.manual_seed(0)
    lat = HatLattice(5, 11)
    sizes = lat.sizes
    # 1-D moments of 1 and x against each hat: int phi_i = vol_i, int phi_i x = vol_i x_i except at the two ends
    mom = []
    for n in sizes:
        h = 1 / (n - 1)
        x = torch.linspace(0, 1, n, dtype=torch.float64)
        one = torch.full((n,), h, dtype=torch.float64)
        one[0] = one[-1] = h / 2
        lin = one * x
        lin[0] = h * h / 6
        lin[-1] = h / 2 - h * h / 6
        mom.append((one, lin))
    # f = 1 + 0.5 u - 0.3 v + 0.4 zz + 0.2 pp + 0.3 u zz  (multilinear)
    terms = [(1.0, (0, 0, 0, 0)), (0.5, (1, 0, 0, 0)), (-0.3, (0, 1, 0, 0)), (0.4, (0, 0, 1, 0)), (0.2, (0, 0, 0, 1)),
             (0.3, (1, 0, 1, 0))]
    m = torch.zeros(*sizes, dtype=torch.float64)
    for c, e in terms:
        m += c * torch.einsum("a,b,c,d->abcd", *[mom[ax][e[ax]] for ax in range(4)])
    f = lambda q: 1 + .5 * q[:, 0] - .3 * q[:, 1] + .4 * q[:, 2] + .2 * q[:, 3] + .3 * q[:, 0] * q[:, 2]
    values = m.reshape(-1, 1).repeat(1, 3).to(torch.float32)
    q = torch.rand(20000, 4, dtype=torch.float64)
    q[:2000, 0] = 0.0                                                   # on a lattice edge
    cell = torch.zeros(len(q), dtype=torch.long)
    k = consistent_values(values, sizes)
    dk = lat.density(k.to(torch.float64), cell, q)[:, 0]
    dl = lat.density(values.to(torch.float64), cell, q)[:, 0]
    du = lat.density(uniform_values(values, sizes).to(torch.float64), cell, q)[:, 0]
    mean = float(m.sum())                                               # int f over the unit cube
    res = dict(consistent_max_abs_err=float((dk - f(q)).abs().max()),
               lumped_max_abs_err=float((dl - f(q)).abs().max()),
               lumped_edge_mean_err=float((dl[:2000] - f(q[:2000])).mean()),
               expected_edge_bias_u=float((0.5 + 0.3 * q[:2000, 2]).mean() * (1 / 4) / 3),
               uniform_max_abs_err=float((du - mean).abs().max()))
    print(json.dumps(res))
    assert res["consistent_max_abs_err"] < 1e-5, res                    # float32 storage of the moments
    assert res["uniform_max_abs_err"] < 1e-5, res
    assert res["lumped_max_abs_err"] > 1e-3, res
    return res


# ------------------------------------------------------------------ address maps of the camera's x1 records
def address_maps(car, samples, res):
    x1 = samples["x1"]
    patch, bins, q, _ = car.address(x1["surface"], x1["point"], x1["direction"])
    pix = x1["pixel"].long()
    n = res * res
    out = {}
    for name, ids in (("patch", patch), ("ring", bins // car.nphi), ("sector", bins % car.nphi), ("bin", bins)):
        ids = ids.long()
        key = pix * (int(ids.max()) + 1) + ids
        uk, cnt = torch.unique(key, return_counts=True)
        up = uk // (int(ids.max()) + 1)
        out[f"count_{name}"] = torch.bincount(up, minlength=n).cpu().numpy().astype(np.int16)
        order = torch.argsort(up * (cnt.max() + 1) + cnt)                # per pixel, the largest count last
        mode = torch.full((n,), -1, dtype=torch.long, device=pix.device)
        mode[up[order]] = (uk % (int(ids.max()) + 1))[order]
        out[f"mode_{name}"] = mode.cpu().numpy().astype(np.int32)
    for j, nm in enumerate(("u", "v", "zz", "pp")):
        s = torch.zeros(n, dtype=torch.float64, device=pix.device).index_add_(0, pix, q[:, j].to(torch.float64))
        c = torch.bincount(pix, minlength=n).clamp_min(1)
        out[f"mean_{nm}"] = (s / c).cpu().numpy().astype(np.float32)
    return out


# ------------------------------------------------------------------ one half
def run_half(out, view, h, L, P, spp, p_launches, arms, p_packets):
    t_all = time.time()
    seed = D.P["seeds"]["coflo"] + 100000 * h
    ci = CB.CONFIG_INDEX[view]
    comp = D.components("sss")
    ops = comp["operators"]
    cfg = D.Config(view, comp, ops, seed + 11 * ci)
    fx, car, spatial = cfg.fx, cfg.car, cfg.spatial
    bs = seed + 50 + 11 * ci
    spec, to_object = PC.medium_parts(fx, car)
    calls = []
    k2, _ = MT.load(CB.V2_KERNEL)
    M = {0: CB.Counted(cfg.medium, "M0_wl139", calls),
         1: CB.Counted(AtomMediumOperator(car, spec, k2, to_object, fx.medium["sigma"], address_product=True),
                       "M1_v2_product", calls),
         2: CB.Counted(CB.PhysicalMediumOperator(AtomMediumOperator(car, spec, k2, to_object, fx.medium["sigma"])),
                       "M2_physical", calls)}
    cam = TransportCamera(fx, car, spp, seed + 77 + 1000 * ci)
    mem("setup")
    base, samples = cam.trace()
    mem("camera_trace")
    res = fx.resolution
    img = lambda x: x.reshape(res, res, 3).cpu().numpy().astype(np.float32)
    reads, t = {}, {}
    maps = address_maps(car, samples, res)
    lat_sizes = HatLattice(5, 11).sizes

    def read3(arm, name, field):
        mem(f"{arm}_{name}_state")
        reads[f"{arm}|{name}|L"] = img(cam.read(samples, field, where="x1"))
        mem(f"{arm}_{name}_readL")
        host = field.values.cpu()                    # the readouts transform the moments in place, then restore them
        for tag, fn in (("K", consistent_values), ("U", uniform_values)):
            fn(field.values, lat_sizes, out=field.values)
            reads[f"{arm}|{name}|{tag}"] = img(cam.read(samples, field, where="x1"))
            field.values.copy_(host)
            release_device_memory()
            mem(f"{arm}_{name}_read{tag}")
        del host

    def respond(inc, step, m):
        release_device_memory()                     # both allocator caches, before every step (16 GB card)
        o = apply_response(inc, ops, spatial)
        release_device_memory()
        M[m](inc, o, adapter=fx, launches=L, packets=P, seed=bs + 7 * step)
        release_device_memory()
        return o

    def couple(x, sd):
        release_device_memory()
        y = _couple(fx, car, x, L, P, bs + sd, cfg.medium)
        release_device_memory()
        return y
    s = _source(fx, car, P, L, bs, cfg.medium)
    s_host = s.values.cpu()
    E = global_incident(comp["generator"], cfg.geo, s)
    E_host = E.values.cpu()
    del E, s
    release_device_memory()
    mem("source_generator")
    for arm in [a for a in arms if a in ("C0", "C1", "C2")]:
        m = int(arm[1])
        t0 = time.time()
        s = FunctionalField(car, 7, 7, values=s_host.to(car.device))
        q = respond(s, 1, m)
        del s
        read3(arm, "q", q)
        E1 = couple(q, 101)
        del q
        single = respond(E1, 2, m)
        del E1
        read3(arm, "single", single)
        inc5 = couple(single, 202)
        del single
        explicit = respond(inc5, 5, m)
        del inc5
        read3(arm, "explicit", explicit)
        del explicit
        E = FunctionalField(car, 7, 7, values=E_host.to(car.device))
        SE = respond(E, 3, m)
        del E
        inc4 = couple(SE, 303)
        del SE
        learned = respond(inc4, 4, m)
        del inc4
        read3(arm, "learned", learned)
        del learned
        release_device_memory()
        t[arm] = time.time() - t0
        print(json.dumps(dict(half=h, arm=arm, seconds=round(t[arm], 1), gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                              at=time.strftime("%H:%M:%S"))), flush=True)
    if "P" in arms:
        for group, sd in ((("q", "Y2"), 920), (("Yh", "b6"), 940)):
            t0 = time.time()
            phys = {k: FunctionalField(car, 5, 11) for k in group}
            probe_states(fx, car, phys, 6, p_packets, p_launches, bs + sd)
            mem(f"P_trace_{'_'.join(group)}")
            for k in group:
                read3("P", k, phys[k])
            del phys
            release_device_memory()
            t[f"P_{'_'.join(group)}"] = time.time() - t0
            print(json.dumps(dict(half=h, group=group, seconds=round(time.time() - t0, 1),
                                  gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), at=time.strftime("%H:%M:%S"))), flush=True)
    for k in ("L1", "L2", "EMIT"):
        reads[f"base|{k}"] = img(base[k])
    surface, medium = D.pixel_rois(fx)
    reads["roi|surface"], reads["roi|medium"] = surface, medium
    tag = view.replace(":", "_")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"reads_{tag}_h{h}.npz", **reads)
    np.savez_compressed(out / f"maps_{tag}_h{h}.npz", **maps)
    rec = dict(view=view, half=h, seed=seed, build_seed=bs, camera_seed=seed + 77 + 1000 * ci, launches=L, packets=P,
               p_launches=p_launches, p_packets=p_packets, spp=spp, arms=arms, timing=t, total_seconds=time.time() - t_all, calls=calls,
               peak_gb=torch.cuda.max_memory_allocated() / 1e9, environment=PC.environment(),
               coflo_package=str(Path(coflo.__file__).resolve()), field_module=str(Path(sys.modules[FunctionalField.__module__].__file__).resolve()),
               v2_kernel=str(CB.V2_KERNEL), patches=car.NP, nz=car.nz, nphi=car.nphi)
    (out / f"record_{tag}_h{h}.json").write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps(dict(half=h, done=True, peak_gb=rec["peak_gb"], seconds=round(rec["total_seconds"], 1))), flush=True)
    del cfg, cam, base, samples, M, s_host, E_host
    release_device_memory()


def run(out, view="sss:0", halves="0,1", launches=None, packets=None, spp=None, p_launches=None, arms="C0,C1,C2,P",
        p_packets=None):
    S = D.S
    L, P = int(launches or S["launches"]), int(packets or S["packets"])
    spp = int(spp or S["camera_spp_per_half"])
    p_packets = int(p_packets or P)
    p_launches = int(p_launches or 16 * L)
    for h in [int(x) for x in str(halves).split(",")]:
        if (out / f"record_{view.replace(':', '_')}_h{h}.json").exists():
            print(f"skip half {h}", flush=True)
            continue
        run_half(out, view, h, L, P, spp, p_launches, arms.split(","), p_packets)


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    else:
        kw = dict(a.split("=", 1) for a in sys.argv[3:])
        run(Path(sys.argv[2]).resolve(), **kw)
