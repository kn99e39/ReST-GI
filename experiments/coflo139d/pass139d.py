"""WL139D: pass decomposition of the canonical CoFLO production on the WL101 SSS Sphere room (Phase D view sss:0).

Every stage of the production (source, responses, couplings, Global generator and its bottlenecks, readout, path
classes) is evaluated on its own: fed the physical input, compared with the physical output (worklog 139D, stage
graph and tests). Physical per-order fields come from one light tracer with the production encoders and are kept on
disk between stages; at most two states are on the device.

  python experiments/coflo139d/pass139d.py run OUT [view=sss:0] [halves=0,1] [launches=128] [packets=1048576]
                                           [p_launches=512] [p_packets=1048576] [spp=64] [fields=DIR] [only=...]
  python experiments/coflo139d/pass139d.py check OUT      (encoder and floor checks, small budget)

Outputs per half: reads_<view>_h<h>.npz (camera reads x1 / x2 / x2m under L and K of every state), fields_<view>_h<h>.npz
(address totals of every state, all patches; spatial / angular marginals on the medium boundary), floors_<view>_h<h>.json,
record_<view>_h<h>.json, maps_<view>_h<h>.npz.
"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.environ.setdefault("COFLO_FROZEN", str(ROOT / "results/coflo139c/frozen_coflo_70c51f37")
                      if (ROOT / "results/coflo139c/frozen_coflo_70c51f37").exists() else str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/coflo139c"))
import attrib139c as A                                                  # noqa: E402  (coflo, compose139b, variant)
import numpy as np                                                      # noqa: E402
import torch                                                            # noqa: E402
import coflo                                                            # noqa: E402
from coflo.physical.interop import index_torch, release_device_memory, to_torch3, to_torch_rgb   # noqa: E402
from coflo.physical.tracing import medium_spec_index, trace_light       # noqa: E402
from coflo.rendering.transport_camera import TransportCamera            # noqa: E402
from coflo.training import medium_training as MT                        # noqa: E402
from coflo.training.global_training import global_incident              # noqa: E402
from coflo.training.targets import probe_states                         # noqa: E402
from coflo.transport.compose import _couple, _source                    # noqa: E402
from coflo.transport.coupling import encode, encode_incidence           # noqa: E402
from coflo.transport.field import FunctionalField                       # noqa: E402
from coflo.transport.lattice import HatLattice                          # noqa: E402
from coflo.transport.medium import AtomMediumOperator                   # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fix139d import ConsistentEntryMedium, SmoothExitMedium, assemble_values   # noqa: E402
from coflo.transport.operator import apply_response                     # noqa: E402

CB, D, PC = A.CB, A.CB.D, A.CB.PC
OUT_SIZES, IN_SIZES = HatLattice(5, 11).sizes, HatLattice(7, 7).sizes


def moved(x, device):
    """A copy of a (nested) dict / list of tensors on another device."""
    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, dict):
        return {k: moved(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(moved(v, device) for v in x)
    return x


def gb():
    return round(torch.cuda.max_memory_allocated() / 1e9, 2)


def log(**kw):
    print(json.dumps(dict(kw, gb=gb(), now_gb=round(torch.cuda.memory_allocated() / 1e9, 2), at=time.strftime("%H:%M:%S")),
                     default=str), flush=True)


# ------------------------------------------------------------------ physical per-order fields
def trace_fields(fx, car, spec, depth, count, launches, seed, inc_orders=(), out_orders=(), surface_only=False):
    """Light tracing with the production encoders. inc_orders: {name: [orders]} incident (7x7) fields summed over the
    listed orders (encode_incidence); out_orders: {name: [orders]} outgoing (5x11) fields (the probe_states encoder).
    surface_only: hits on the medium boundary absorb (allow), so only surface-only paths depart."""
    fi = {k: FunctionalField(car, 7, 7) for k in dict(inc_orders)}
    fo = {k: FunctionalField(car, 5, 11) for k in dict(out_orders)}
    inc_at, out_at = {}, {}
    for k, ords in dict(inc_orders).items():
        for o in ords:
            inc_at.setdefault(o, []).append(fi[k])
    for k, ords in dict(out_orders).items():
        for o in ords:
            out_at.setdefault(o, []).append(fo[k])

    def on_inc(order, inc):
        for f in inc_at.get(order, ()):
            encode_incidence(f, car, inc)

    def on_dep(order, dep):
        targets = out_at.get(order, ())
        if not targets:
            return
        surface = index_torch(dep.surface)
        if len(surface) == 0:
            return
        point, direction, flux = to_torch3(dep.point), to_torch3(dep.packets.direction), to_torch_rgb(dep.packets.flux)
        for f in targets:
            encode(f, car, surface, point, direction, flux)

    allow = None
    if surface_only:
        def allow(order, si, index):
            import mitsuba as mi
            return index != mi.UInt32(spec)
    for s in range(launches):
        trace_light(fx, count, depth, seed + s, on_inc if inc_at else None, on_dep if out_at else None, allow=allow)
        release_device_memory()
    for f in list(fi.values()) + list(fo.values()):
        f.values /= launches
    return fi, fo


# ------------------------------------------------------------------ field summaries
def summary(field, medium_patches):
    """Address totals [NP, NB, 3] (all patches) and, on the medium boundary, spatial / angular marginals."""
    car, lat = field.carrier, field.lattice
    s, a = lat.sizes[0] * lat.sizes[1], lat.sizes[2] * lat.sizes[3]
    v = field.values.view(car.NP, car.NB, s, a, 3)
    tot = v.sum((2, 3)).float().cpu().numpy()
    m = v[medium_patches].float()
    return dict(total=tot, spatial=m.sum(3).cpu().numpy(), angular=m.sum(2).cpu().numpy())


# ------------------------------------------------------------------ generator floors
def chunked_moments(gen, values, P, NB, chunk=64):
    """gen.moments in patch chunks (same per-element reduction; avoids a full-size einsum copy on the 12 GB card)."""
    v = values.view(P, NB, gen.per, 3)
    out = torch.empty(P, NB, 5, 3, dtype=torch.float32, device=values.device)
    for p0 in range(0, P, chunk):
        out[p0:p0 + chunk] = torch.einsum("rn,pbnc->pbrc", gen.moment_basis, v[p0:p0 + chunk].to(torch.float32))
    return out


@torch.no_grad()
def incident_E(gen, geo, source, chunk=64):
    """coflo.training.global_training.global_incident with chunked moments."""
    out = FunctionalField(source.carrier, gen.s, gen.a)
    moments = chunked_moments(gen, source.values, geo.P, geo.NB)
    t = gen.tokens(geo)
    z = gen.receiver_latent(t, gen.sender_latent(t, geo, moments))
    view = out.values.view(geo.P, geo.NB, gen.per, 3)
    for p0 in range(0, geo.P, chunk):
        patches = torch.arange(p0, min(p0 + chunk, geo.P), device=out.values.device)
        view[patches] = gen.decode(t, geo, z, patches).to(view.dtype)
    return out


def generator_parts(gen, geo, s_values):
    with torch.no_grad():
        t = gen.tokens(geo)
        moments = chunked_moments(gen, s_values, geo.P, geo.NB)
        u = gen.sender_latent(t, geo, moments)
        P = t.shape[0]
        Q = torch.nn.functional.softplus(gen.head_Q(t)).view(P, 3, gen.RHO, gen.K)
        Pm = torch.nn.functional.softplus(gen.head_P(t)).view(P, 3, gen.K, gen.RHO)
        g = torch.einsum("pcrk,pck->cr", Q, u)
        z = torch.einsum("pckr,cr->pck", Pm, g)
        a = torch.nn.functional.softplus(gen.head_a(gen._tb(t, geo))).view(P, geo.NB, 3, gen.R_out, gen.K)
        B = gen.modes()
        gamma = torch.exp(gen.log_scale)
    return dict(t=t, u=u, g=g, z=z, Pm=Pm, a=a, B=B, gamma=gamma)


def floors(parts, target, chunk=64):
    """Least-squares floors against an incident target [P, NB, per, 3] (device, float32): coefficients of F_B (per
    (patch, bin) mode coefficients), F_a (z_p free), F_P (g free) and the actual z. Returns coefficient tensors."""
    a, B, gamma, Pm = parts["a"], parts["B"].double(), parts["gamma"].double(), parts["Pm"].double()
    P, NB = a.shape[0], a.shape[1]
    G = B @ B.T                                                         # [R, R]
    Gi = torch.linalg.inv(G)
    coef_B = torch.empty(P, NB, 3, B.shape[0], dtype=torch.float64, device=a.device)
    AtA = torch.empty(P, 3, a.shape[-1], a.shape[-1], dtype=torch.float64, device=a.device)
    Ate = torch.empty(P, 3, a.shape[-1], dtype=torch.float64, device=a.device)
    for p0 in range(0, P, chunk):
        sl = slice(p0, min(p0 + chunk, P))
        Be = torch.einsum("rn,pbnc->pbcr", B, target[sl].double())       # [p, NB, 3, R]
        coef_B[sl] = torch.einsum("rs,pbcs->pbcr", Gi, Be)
        ab = a[sl].double()                                             # [p, NB, 3, R, K]
        AtA[sl] = gamma ** 2 * torch.einsum("pbcrk,rs,pbcsl->pckl", ab, G, ab)
        Ate[sl] = gamma * torch.einsum("pbcrk,pbcr->pck", ab, Be)
    # the normal matrices are near singular (softplus factors are strongly collinear): minimum-norm solutions
    z_a = torch.einsum("pckl,pcl->pck", torch.linalg.pinv(AtA, hermitian=True, rtol=1e-13), Ate)
    M = torch.einsum("pckr,pckl,pcls->crs", Pm, AtA, Pm)
    rhs = torch.einsum("pckr,pck->cr", Pm, Ate)
    g_P = torch.einsum("crs,cs->cr", torch.linalg.pinv(M, hermitian=True, rtol=1e-13), rhs)
    z_P = torch.einsum("pckr,cr->pck", Pm, g_P)
    return dict(B=coef_B, a=z_a, P=z_P, actual=parts["z"].double())


def floor_field(parts, kind, coef, car, chunk=64):
    """Incident field of one floor (values on the 7x7 lattice, float32)."""
    a, B, gamma = parts["a"], parts["B"].double(), parts["gamma"].double()
    P, NB = a.shape[0], a.shape[1]
    out = FunctionalField(car, 7, 7)
    view = out.values.view(P, NB, B.shape[1], 3)
    for p0 in range(0, P, chunk):
        sl = slice(p0, min(p0 + chunk, P))
        if kind == "B":
            c = coef[sl]
        else:
            c = gamma * torch.einsum("pbcrk,pck->pbcr", a[sl].double(), coef[sl])
        view[sl] = torch.einsum("pbcr,rn->pbnc", c, B).to(view.dtype)
    return out


def fsum(x, chunk=1 << 24):
    x = x.reshape(-1)
    return sum(float(x[i:i + chunk].sum(dtype=torch.float64)) for i in range(0, x.numel(), chunk))


def negshare(x, chunk=1 << 24):
    x = x.reshape(-1)
    neg = sum(float(x[i:i + chunk].clamp_max(0).sum(dtype=torch.float64)) for i in range(0, x.numel(), chunk))
    tot = sum(float(x[i:i + chunk].abs().sum(dtype=torch.float64)) for i in range(0, x.numel(), chunk))
    return -neg / max(tot, 1e-300)


def rel(x, ref, chunk=1 << 24):
    """Relative L2 of x against ref (any shapes with equal element count), in float64 chunks."""
    x, ref = x.reshape(-1), ref.reshape(-1)
    num = den = 0.0
    for i in range(0, x.numel(), chunk):
        a, r = x[i:i + chunk].double(), ref[i:i + chunk].double()
        num += float(((a - r) ** 2).sum())
        den += float((r ** 2).sum())
    return (num / max(den, 1e-300)) ** .5


# ------------------------------------------------------------------ source encoding
def moment_reconstruction(s_field, gen):
    """s projected on the span of the 5 bin moments the generator reads (least squares on the node values)."""
    Mb = gen.moment_basis.to(s_field.values.device).double()          # [5, per]
    Gi = torch.linalg.inv(Mb @ Mb.T)
    car = s_field.carrier
    v = s_field.values.view(car.NP, car.NB, -1, 3)
    out = FunctionalField(car, 7, 7)
    o = out.values.view(car.NP, car.NB, -1, 3)
    for p0 in range(0, car.NP, 64):
        sl = slice(p0, min(p0 + 64, car.NP))
        m = torch.einsum("rn,pbnc->pbrc", Mb, v[sl].double())
        o[sl] = torch.einsum("rn,rs,pbsc->pbnc", Mb, Gi, m).to(o.dtype)
    return out


# ------------------------------------------------------------------ one half
def run_half(out, fdir, view, h, L, P, spp, PL, PP, only):
    t_all = time.time()
    seed = D.P["seeds"]["coflo"] + 100000 * h
    ci = CB.CONFIG_INDEX[view]
    comp = D.components("sss")
    ops, gen = comp["operators"], comp["generator"]
    cfg = D.Config(view, comp, ops, seed + 11 * ci)
    fx, car, spatial = cfg.fx, cfg.car, cfg.spatial
    # 12 GB card: the group operators (2 GB) wait on the host and are on the device only inside apply_response
    ops_host = {g: K.cpu() for g, K in ops.items()}
    comp["operators"] = ops = None
    release_device_memory()
    bs = seed + 50 + 11 * ci
    spec, to_object = PC.medium_parts(fx, car)
    mp = torch.nonzero(car.patch_surface == spec)[:, 0]
    calls = []
    k2, _ = MT.load(CB.V2_KERNEL)
    M = {0: CB.Counted(cfg.medium, "M0_wl139", calls),
         1: CB.Counted(AtomMediumOperator(car, spec, k2, to_object, fx.medium["sigma"], chunk=16384, address_product=True),
                       "M1_v2_product", calls),
         2: CB.Counted(CB.PhysicalMediumOperator(AtomMediumOperator(car, spec, k2, to_object, fx.medium["sigma"], chunk=16384)),
                       "M2_physical", calls)}
    if only is not None and ({"C3", "RFIX", "FIX"} & only):
        M[3] = CB.Counted(SmoothExitMedium(cfg.medium), "M3_smooth_exit", calls)     # candidate fix B (fix139d.py)
    if only is not None and ({"C4", "FIXC"} & only):
        M[4] = CB.Counted(ConsistentEntryMedium(
            AtomMediumOperator(car, spec, k2, to_object, fx.medium["sigma"], chunk=16384, address_product=True),
            car, mp, A.consistent_values), "M4_v2_consistent_entry", calls)          # candidate fix C (fix139d.py)
    cam = TransportCamera(fx, car, spp, seed + 77 + 1000 * ci)
    base, samples = cam.trace()
    samples_host = moved(samples, "cpu")        # the camera records wait on the host (12 GB card)
    del samples
    release_device_memory()
    res = fx.resolution
    img = lambda x: x.reshape(res, res, 3).cpu().numpy().astype(np.float32)
    reads, fields, info, t = {}, {}, {}, {}
    tag = view.replace(":", "_")
    fdir = fdir / f"{tag}_h{h}"
    fdir.mkdir(parents=True, exist_ok=True)
    log(event="setup", half=h, patches=car.NP, medium_patches=len(mp))

    def read(name, field):
        """Camera reads of an outgoing state under L, then K (moments transformed in place and restored)."""
        samples = moved(samples_host, car.device)
        for w, kw in (("x1", dict(where="x1")), ("x2", {}), ("x2m", dict(medium_only=True))):
            reads[f"{name}|L|{w}"] = img(cam.read(samples, field, **kw))
        host = field.values.cpu()
        A.consistent_values(field.values, OUT_SIZES, out=field.values)
        for w, kw in (("x1", dict(where="x1")), ("x2", {}), ("x2m", dict(medium_only=True))):
            reads[f"{name}|K|{w}"] = img(cam.read(samples, field, **kw))
        field.values.copy_(host)
        assemble_values(field.values, car, OUT_SIZES)                   # candidate fix D: assembled readout
        for w, kw in (("x1", dict(where="x1")), ("x2", {}), ("x2m", dict(medium_only=True))):
            reads[f"{name}|A|{w}"] = img(cam.read(samples, field, **kw))
        field.values.copy_(host)
        assemble_values(field.values, car, OUT_SIZES, normal_pole=True)  # A2: A + the normal-direction pole
        for w, kw in (("x1", dict(where="x1")), ("x2", {}), ("x2m", dict(medium_only=True))):
            reads[f"{name}|A2|{w}"] = img(cam.read(samples, field, **kw))
        field.values.copy_(host)
        del host, samples
        release_device_memory()

    def keep(name, field):
        for k, v in summary(field, mp).items():
            fields[f"{name}|{k}"] = v

    def respond(inc, step_seed, m, medium_rows=True):
        release_device_memory()
        dev_ops = {g: K.to(car.device) for g, K in ops_host.items()}
        o = apply_response(inc, dev_ops, spatial)
        del dev_ops
        release_device_memory()
        if m is not None and medium_rows:
            M[m](inc, o, adapter=fx, launches=L, packets=P, seed=step_seed)
            release_device_memory()
        return o

    def couple(x, sd):
        release_device_memory()
        y = _couple(fx, car, x, L, P, sd, cfg.medium)
        release_device_memory()
        return y

    def save(name, field):
        torch.save(field.values.cpu(), fdir / f"{name}.pt")

    def load(name, s, a):
        return FunctionalField(car, s, a, values=torch.load(fdir / f"{name}.pt").to(car.device))

    def want(k):
        return only is None or k in only

    # ---------------- physical passes
    passes = [("P1", 2, {"e2": [2]}, {"b1": [1]}, False), ("P2", 3, {"e3": [3]}, {"b2": [2]}, False),
              ("P3", 4, {"e4": [4]}, {"b3": [3]}, False), ("P4", 6, {}, {"b45": [4, 5], "b6": [6]}, False),
              ("P5", 3, {}, {"b12s": [1, 2], "b3s": [3]}, True)]
    for i, (pn, depth, inc, outo, so) in enumerate(passes):
        if not want(pn):
            continue
        names = list(inc) + list(outo)
        if all((fdir / f"{n}.pt").exists() for n in names):
            # resume: the saved fields still need their summaries and camera reads
            for n in names:
                f = load(n, 5, 11) if n in outo else load(n, 7, 7)
                keep(f"P|{n}", f)
                if n in outo:
                    read(f"P|{n}", f)
                del f
                release_device_memory()
            log(event="skip_pass", name=pn)
            continue
        t0 = time.time()
        fi, fo = trace_fields(fx, car, spec, depth, PP, PL, bs + 960 + 10 * i, inc, outo, surface_only=so)
        for n in list(fi) + list(fo):
            f = fi.get(n, fo.get(n))
            save(n, f)
            keep(f"P|{n}", f)
            if n in fo:
                read(f"P|{n}", f)
            del f
        del fi, fo
        release_device_memory()
        t[pn] = time.time() - t0
        log(event="pass", name=pn, seconds=round(t[pn], 1))
    if want("P3") or want("G"):
        if not (fdir / "eg.pt").exists():
            eg = torch.load(fdir / "e3.pt") + torch.load(fdir / "e4.pt")
            torch.save(eg, fdir / "eg.pt")
            del eg

    # ---------------- MSPLIT (Amendment 3): split of the order-2 medium response into its terms and factors.
    # Input: the physical e2. Outputs are medium-operator-only states (no surface response), medium rows kept on the
    # host: M0 scattered / ballistic, M1 scattered / ballistic, M2 (physical walks + the same sampled ballistic as M1,
    # same seed), and hybrids of address totals x within-address shape (joint, and spatial x angular marginals).
    if only is not None and "MSPLIT" in only:
        t0 = time.time()
        sd = bs + 900
        e2 = load("e2", 7, 7)
        rows = {}

        def medium_rows(fn):
            o = FunctionalField(car, 5, 11)
            fn(o)
            r = o.values.view(car.NP, car.NB, -1, 3)[mp].to(torch.float64).cpu()
            del o
            release_device_memory()
            return r

        kw = dict(adapter=fx, launches=L, packets=P, seed=sd)
        rows["M0s"] = medium_rows(lambda o: M[0].op.scattered(e2, o))
        rows["M0b"] = medium_rows(lambda o: M[0].op.ballistic(fx, e2, o, launches=L, packets=P, seed=sd))
        rows["M1s"] = medium_rows(lambda o: M[1](e2, o, terms=("scattered",), **kw))
        rows["M1b"] = medium_rows(lambda o: M[1](e2, o, terms=("ballistic",), **kw))
        rows["M2"] = medium_rows(lambda o: M[2](e2, o, **kw))
        del e2
        release_device_memory()
        rows["M2s"] = rows["M2"] - rows["M1b"]
        S, Aa = OUT_SIZES[0] * OUT_SIZES[1], OUT_SIZES[2] * OUT_SIZES[3]

        def parts(r):
            v = r.view(len(mp), car.NB, S, Aa, 3)
            tot = v.sum((2, 3))
            safe = tot.clamp_min(1e-30)[:, :, None, None]
            s1 = tot.clamp_min(1e-30)[:, :, None, :]                                    # [Pm, NB, 1, 3]
            return tot, v / safe, v.sum(3) / s1, v.sum(2) / s1                          # total, joint, spatial, angular

        t0s, j0, s0, a0 = parts(rows["M0s"])
        t2s, j2, s2, a2 = parts(rows["M2s"])
        prod = lambda tot, sp, an: (tot[:, :, None, None] * sp[:, :, :, None] * an[:, :, None, :]).reshape(len(mp), car.NB, -1, 3)
        rows["H_T0_J2"] = (t0s[:, :, None, None] * j2).reshape(len(mp), car.NB, -1, 3)
        rows["H_T2_J0"] = (t2s[:, :, None, None] * j0).reshape(len(mp), car.NB, -1, 3)
        rows["H_T2_S2_A2"] = prod(t2s, s2, a2)
        rows["H_T2_S2_A0"] = prod(t2s, s2, a0)
        rows["H_T2_S0_A2"] = prod(t2s, s0, a2)
        rows["H_T0_S2_A2"] = prod(t0s, s2, a2)
        del t0s, j0, s0, a0, t2s, j2, s2, a2
        for n, r in rows.items():
            o = FunctionalField(car, 5, 11)
            o.values.view(car.NP, car.NB, -1, 3)[mp] = r.to(o.values.dtype).to(car.device)
            keep(f"MS|{n}", o)
            read(f"MS|{n}", o)
            del o
            release_device_memory()
        del rows
        t["MSPLIT"] = time.time() - t0
        log(event="test", name="MSPLIT", seconds=round(t["MSPLIT"], 1))
        if only == {"MSPLIT"}:
            out.mkdir(parents=True, exist_ok=True)
            reads["roi|surface"], reads["roi|medium"] = D.pixel_rois(fx)
            np.savez_compressed(out / f"reads_{tag}_h{h}_MSPLIT.npz", **reads)
            np.savez_compressed(out / f"fields_{tag}_h{h}_MSPLIT.npz", **fields)
            rec = dict(view=view, half=h, seed=seed, build_seed=bs, msplit_seed=sd, launches=L, packets=P, spp=spp,
                       timing=t, total_seconds=time.time() - t_all, calls=calls, peak_gb=gb(), only=["MSPLIT"])
            (out / f"record_{tag}_h{h}_MSPLIT.json").write_text(json.dumps(rec, indent=1, default=str))
            log(event="half_done", half=h, seconds=round(rec["total_seconds"], 1))
            return

    # ---------------- REPR (Amendment 8): representation + readout floor with a known smooth field, no transport.
    # A smooth analytic outgoing radiance on the medium boundary is projected onto the production lattice by uniform
    # quadrature (hat splat, as every deposit) and read by the camera under L and K; the truth is the same function
    # evaluated at the camera's own address coordinates.
    if only is not None and "REPR" in only:
        t0 = time.time()
        lp = torch.as_tensor(fx.light_list[0]["pos"], dtype=torch.float64, device=car.device)
        tint = torch.tensor([1.0, 0.8, 0.6], dtype=torch.float64, device=car.device)

        def L_of(point, nrm, w):
            l = torch.nn.functional.normalize(lp - point, dim=-1)
            a = 0.2 + torch.exp(2 * (nrm * l).sum(-1))
            b = 0.6 + 0.4 * (w * nrm).sum(-1) + 0.2 * (w * l).sum(-1)
            return (a * b)[:, None] * tint

        class Analytic:
            def radiance(self, patch, bins, q):
                point, nrm, w = car.rays(patch, bins, q)
                return L_of(point, nrm, w)

        f = FunctionalField(car, 5, 11)
        g = torch.Generator(device=car.device).manual_seed(int(bs + 990))
        NA = len(mp) * car.NB
        for _ in range(L):
            ai = torch.randint(0, NA, (P,), generator=g, device=car.device)
            patch, bins = mp[ai // car.NB], ai % car.NB
            q = torch.rand((P, 4), generator=g, dtype=torch.float64, device=car.device)
            point, nrm, w = car.rays(patch, bins, q)
            meas = car.patch_area[patch] * car.bin_projected[bins]
            f.add(patch, bins, q, L_of(point, nrm, w) * (meas * NA / (P * L))[:, None])
            del ai, patch, bins, q, point, nrm, w, meas
        read("REPR", f)
        keep("REPR", f)
        del f
        release_device_memory()
        samples = moved(samples_host, car.device)
        for wn, kw in (("x1", dict(where="x1")), ("x2", {}), ("x2m", dict(medium_only=True))):
            im = img(cam.read(samples, Analytic(), **kw))
            reads[f"REPRtruth|L|{wn}"] = im
            reads[f"REPRtruth|K|{wn}"] = im
            reads[f"REPRtruth|A|{wn}"] = im
            reads[f"REPRtruth|A2|{wn}"] = im
        del samples
        release_device_memory()
        t["REPR"] = time.time() - t0
        log(event="test", name="REPR", seconds=round(t["REPR"], 1))
        if only == {"REPR"}:
            out.mkdir(parents=True, exist_ok=True)
            reads["roi|surface"], reads["roi|medium"] = D.pixel_rois(fx)
            np.savez_compressed(out / f"reads_{tag}_h{h}_REPR.npz", **reads)
            np.savez_compressed(out / f"fields_{tag}_h{h}_REPR.npz", **fields)
            rec = dict(view=view, half=h, seed=seed, build_seed=bs, repr_seed=bs + 990, launches=L, packets=P, spp=spp,
                       timing=t, total_seconds=time.time() - t_all, peak_gb=gb(), only=["REPR"])
            (out / f"record_{tag}_h{h}_REPR.json").write_text(json.dumps(rec, indent=1, default=str))
            log(event="half_done", half=h, seconds=round(rec["total_seconds"], 1))
            return

    # ---------------- source and generator
    s = _source(fx, car, P, L, bs, cfg.medium)
    s_host = s.values.cpu()
    keep("C|s", s)
    E = incident_E(gen, cfg.geo, s)
    E_host = E.values.cpu()
    keep("C|E", E)
    del E, s
    release_device_memory()

    # ---------------- canonical chains
    for m in (0, 1, 2, 3, 4):
        arm = f"C{m}"
        if not want(arm) or (m >= 3 and (only is None or arm not in only)):
            continue
        t0 = time.time()
        s = FunctionalField(car, 7, 7, values=s_host.to(car.device))
        q = respond(s, bs + 7, m)
        del s
        read(f"{arm}|q", q)
        keep(f"{arm}|q", q)
        E1 = couple(q, bs + 101)
        del q
        keep(f"{arm}|E1", E1)
        single = respond(E1, bs + 14, m)
        del E1
        read(f"{arm}|single", single)
        keep(f"{arm}|single", single)
        inc5 = couple(single, bs + 202)
        del single
        keep(f"{arm}|E5", inc5)
        explicit = respond(inc5, bs + 35, m)
        del inc5
        read(f"{arm}|explicit", explicit)
        keep(f"{arm}|explicit", explicit)
        del explicit
        E = FunctionalField(car, 7, 7, values=E_host.to(car.device))
        SE = respond(E, bs + 21, m)
        del E
        read(f"{arm}|SE", SE)
        keep(f"{arm}|SE", SE)
        inc4 = couple(SE, bs + 303)
        del SE
        keep(f"{arm}|E4", inc4)
        learned = respond(inc4, bs + 28, m)
        del inc4
        read(f"{arm}|learned", learned)
        keep(f"{arm}|learned", learned)
        del learned
        release_device_memory()
        t[arm] = time.time() - t0
        log(event="arm", name=arm, seconds=round(t[arm], 1))

    # ---------------- stage-local response tests R_k^m (k = 2, 3; k = 1 is the arms' q)
    for k in (2, 3):
        if not want(f"R{k}"):
            continue
        t0 = time.time()
        for m in (0, 1, 2):
            e = load(f"e{k}", 7, 7)
            o = respond(e, bs + 500 + 10 * k + m, m)
            del e
            read(f"R{k}m{m}", o)
            keep(f"R{k}m{m}", o)
            del o
        t[f"R{k}"] = time.time() - t0
        log(event="test", name=f"R{k}", seconds=round(t[f"R{k}"], 1))

    # ---------------- candidate fix B: local responses and the scattered term alone (order 2)
    if only is not None and "RFIX" in only:
        t0 = time.time()
        for k in (2, 3):
            e = load(f"e{k}", 7, 7)
            o = respond(e, bs + 500 + 10 * k + 3, 3)
            del e
            read(f"R{k}m3", o)
            keep(f"R{k}m3", o)
            del o
        e2 = load("e2", 7, 7)
        o = FunctionalField(car, 5, 11)
        M[3].op.scattered(e2, o)
        del e2
        r = o.values.view(car.NP, car.NB, -1, 3)[mp].clone()
        o.values.zero_()
        o.values.view(car.NP, car.NB, -1, 3)[mp] = r
        del r
        read("MS|M3s", o)
        keep("MS|M3s", o)
        del o
        release_device_memory()
        t["RFIX"] = time.time() - t0
        log(event="test", name="RFIX", seconds=round(t["RFIX"], 1))

    # ---------------- stage-local coupling tests C_k (k = 1, 2)
    for k in (1, 2):
        if not want(f"C{k}t"):
            continue
        t0 = time.time()
        b = load(f"b{k}", 5, 11)
        e = couple(b, bs + 600 + 10 * k)
        del b
        keep(f"Ct{k}|inc", e)
        o = respond(e, bs + 650 + 10 * k, 2)
        del e
        read(f"Ct{k}", o)
        keep(f"Ct{k}", o)
        del o
        t[f"C{k}t"] = time.time() - t0
        log(event="test", name=f"C{k}t", seconds=round(t[f"C{k}t"], 1))

    # ---------------- generator floors G_x
    if want("G"):
        t0 = time.time()
        s = FunctionalField(car, 7, 7, values=s_host.to(car.device))
        parts = generator_parts(gen, cfg.geo, s.values)
        del s
        eg = torch.load(fdir / "eg.pt").to(car.device).view(car.NP, car.NB, -1, 3)
        co = floors(parts, eg)
        fl = dict(g_actual=parts["g"].cpu().tolist(), gamma=float(parts["gamma"]))
        for kind in ("B", "a", "P", "actual"):
            f = floor_field(parts, kind, co[kind], car)
            v = f.values.view(car.NP, car.NB, -1, 3)
            fl[kind] = dict(rel_all=rel(v, eg), rel_medium=rel(v[mp], eg[mp]),
                            flux_ratio=fsum(v) / fsum(eg), negative_share=negshare(v))
            f.values.clamp_(min=0)
            fl[kind]["rel_all_clamped"] = rel(v, eg)
            keep(f"G{kind}|inc", f)
            save(f"G{kind}", f)
            del f, v
            release_device_memory()
        del eg, co
        release_device_memory()
        for kind in ("B", "a", "P", "actual"):
            f = load(f"G{kind}", 7, 7)
            o = respond(f, bs + 700, 2)
            del f
            read(f"G{kind}", o)
            keep(f"G{kind}", o)
            del o
        e = load("eg", 7, 7)
        o = respond(e, bs + 700, 2)
        del e
        read("Gref", o)
        keep("Gref", o)
        del o, parts
        info["floors"] = fl
        t["G"] = time.time() - t0
        log(event="test", name="G", seconds=round(t["G"], 1), floors={k: v for k, v in fl.items() if isinstance(v, dict)})

    # ---------------- source encoding
    if want("ENC"):
        t0 = time.time()
        s = FunctionalField(car, 7, 7, values=s_host.to(car.device))
        sr = moment_reconstruction(s, gen)
        info["encoding"] = dict(rel_all=rel(sr.values, s.values), rel_medium=rel(
            sr.values.view(car.NP, car.NB, -1, 3)[mp], s.values.view(car.NP, car.NB, -1, 3)[mp]),
            negative_share=negshare(sr.values))
        sr.values.clamp_(min=0)
        sr_host = sr.values.cpu()
        del sr
        release_device_memory()
        o = respond(s, bs + 800, 2)
        del s
        read("ENCref", o)
        del o
        sr = FunctionalField(car, 7, 7, values=sr_host.to(car.device))
        del sr_host
        o = respond(sr, bs + 800, 2)
        del sr
        read("ENC", o)
        keep("ENC", o)
        del o
        t["ENC"] = time.time() - t0
        log(event="test", name="ENC", seconds=round(t["ENC"], 1), encoding=info["encoding"])

    # ---------------- surface-only canonical chain
    if want("PATH"):
        t0 = time.time()
        zero = lambda f: f.values.view(car.NP, -1, 3)[mp].zero_()
        s = FunctionalField(car, 7, 7, values=s_host.to(car.device))
        zero(s)
        q = respond(s, bs + 7, None)
        del s
        zero(q)
        E1 = couple(q, bs + 101)
        q_host = q.values.cpu()
        del q
        zero(E1)
        single = respond(E1, bs + 14, None)
        del E1
        zero(single)
        single_host = single.values.cpu()
        del single
        release_device_memory()
        b12 = FunctionalField(car, 5, 11, values=single_host.clone().add_(q_host).to(car.device))
        del q_host
        read("PATH|b12", b12)
        keep("PATH|b12", b12)
        del b12
        release_device_memory()
        single = FunctionalField(car, 5, 11, values=single_host.to(car.device))
        del single_host
        inc5 = couple(single, bs + 202)
        del single
        zero(inc5)
        explicit = respond(inc5, bs + 35, None)
        del inc5
        zero(explicit)
        read("PATH|b3", explicit)
        keep("PATH|b3", explicit)
        del explicit
        release_device_memory()
        t["PATH"] = time.time() - t0
        log(event="test", name="PATH", seconds=round(t["PATH"], 1))

    for k in ("L1", "L2", "EMIT"):
        reads[f"base|{k}"] = img(base[k])
    surface, medium = D.pixel_rois(fx)
    reads["roi|surface"], reads["roi|medium"] = surface, medium
    maps = A.address_maps(car, moved(samples_host, car.device), res)
    out.mkdir(parents=True, exist_ok=True)
    suffix = "" if only is None else "_" + "_".join(sorted(only))
    np.savez_compressed(out / f"reads_{tag}_h{h}{suffix}.npz", **reads)
    np.savez_compressed(out / f"fields_{tag}_h{h}{suffix}.npz", **fields)
    np.savez_compressed(out / f"maps_{tag}_h{h}.npz", **maps, medium_patches=mp.cpu().numpy())
    rec = dict(view=view, half=h, seed=seed, build_seed=bs, camera_seed=seed + 77 + 1000 * ci, launches=L, packets=P,
               p_launches=PL, p_packets=PP, spp=spp, timing=t, total_seconds=time.time() - t_all, calls=calls, info=info,
               peak_gb=gb(), environment=PC.environment(), coflo_package=str(Path(coflo.__file__).resolve()),
               torch=torch.__version__, v2_kernel=str(CB.V2_KERNEL), patches=car.NP, medium_patches=len(mp),
               only=sorted(only) if only else None)
    (out / f"record_{tag}_h{h}{suffix}.json").write_text(json.dumps(rec, indent=1, default=str))
    log(event="half_done", half=h, seconds=round(rec["total_seconds"], 1))
    del cfg, cam, base, samples_host, M, s_host, E_host
    release_device_memory()


def check(out):
    """Encoder check (this tracer's b1 equals probe_states' q for the same seed) and floor check (the floors recover
    the generator's own E)."""
    comp = D.components("sss")
    seed = D.P["seeds"]["coflo"]
    cfg = D.Config("sss:0", comp, comp["operators"], seed)
    fx, car = cfg.fx, cfg.car
    spec, _ = PC.medium_parts(fx, car)
    log(event="check_setup", allocated=round(torch.cuda.memory_allocated() / 1e9, 2))
    res = {}
    for mine, theirs, order in (("b1", "q", 1), ("b2", "Y2", 2)):
        _, fo = trace_fields(fx, car, spec, order, 65536, 2, 4242, {}, {mine: [order]})
        host = fo[mine].values.cpu()
        del fo
        release_device_memory()
        ref = probe_states(fx, car, {theirs: FunctionalField(car, 5, 11)}, order, 65536, 2, 4242)
        res[f"{mine}_vs_{theirs}"] = rel(host.to(car.device), ref[theirs].values)
        del ref, host
        release_device_memory()
    log(event="check_encoder", **res)
    s = _source(fx, car, 65536, 2, 77, cfg.medium)
    log(event="check_source", allocated=round(torch.cuda.memory_allocated() / 1e9, 2))
    E = incident_E(comp["generator"], cfg.geo, s)
    release_device_memory()
    try:                                    # chunked moments against the production path, on a few patches' worth
        E0 = global_incident(comp["generator"], cfg.geo, s)
        res["chunked_E_vs_global_incident"] = rel(E.values, E0.values)
        del E0
    except torch.cuda.OutOfMemoryError:
        res["chunked_E_vs_global_incident"] = "production path does not fit beside the check"
    release_device_memory()
    parts = generator_parts(comp["generator"], cfg.geo, s.values)
    s_host = s.values.cpu()
    del s
    release_device_memory()
    co = floors(parts, E.values.view(car.NP, car.NB, -1, 3))
    for kind in ("B", "a", "P", "actual"):
        f = floor_field(parts, kind, co[kind], car)
        res[f"floor_{kind}_vs_own_E"] = rel(f.values, E.values)
        del f
    del parts, co, E
    release_device_memory()
    s = FunctionalField(car, 7, 7, values=s_host.to(car.device))
    sr = moment_reconstruction(s, comp["generator"])
    gm = lambda v: chunked_moments(comp["generator"], v, car.NP, car.NB)
    res["encoding_moments_preserved"] = rel(gm(sr.values), gm(s.values))
    print(json.dumps(res), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "check.json").write_text(json.dumps(res, indent=1))
    assert res["b1_vs_q"] < 1e-5 and res["b2_vs_Y2"] < 1e-5, res
    assert all(res[f"floor_{k}_vs_own_E"] < 1e-4 for k in ("B", "a", "P", "actual")), res
    assert res["encoding_moments_preserved"] < 1e-5, res
    return res


def main(out, view="sss:0", halves="0,1", launches=128, packets=1048576, p_launches=512, p_packets=1048576, spp=64,
         fields=None, only=None):
    fdir = Path(fields) if fields else out / "fields"
    only = set(only.split(",")) if only else None
    for h in [int(x) for x in str(halves).split(",")]:
        tag = view.replace(":", "_")
        suffix = "" if only is None else "_" + "_".join(sorted(only))
        if (out / f"record_{tag}_h{h}{suffix}.json").exists():
            print(f"skip half {h}", flush=True)
            continue
        run_half(out, fdir, view, h, int(launches), int(packets), int(spp), int(p_launches), int(p_packets), only)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(Path(sys.argv[2]))
    else:
        kw = dict(a.split("=", 1) for a in sys.argv[3:])
        main(Path(sys.argv[2]), **kw)
