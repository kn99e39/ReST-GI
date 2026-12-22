"""WL139A Stage 2 development diagnosis: an atom-level kernel and physical walks on the same atoms of the production
source s of sss:0 pose A; address-level hybrids of their totals and exit marginals locate the residual (n1 at x1 vs
the Phase D R0, medium ROI). Usage: python atomdiag.py KERNEL_DIR [OUT_JSON]"""
import sys, numpy as np, torch, mitsuba as mi
sys.path[:0] = ["C:/Projects/ReST-GI/experiments/coflo139", "C:/Projects/ReST-GI", "C:/Projects/ReST-GI/experiments/ecro_d01b"]
import phase_d as D, phase_c as PC
import stats_b as SB
from coflo.physical.interop import release_device_memory, rng, to_dr3, to_torch3, to_torch_rgb
from coflo.physical.tracing import medium_walk
from coflo.rendering.transport_camera import TransportCamera
from coflo.training import medium_training as MT
from coflo.transport.compose import _source
from coflo.transport.field import FunctionalField
from coflo.transport.medium import AtomMediumOperator, atom_features
KDIR = sys.argv[1]
S, comp = D.S, D.components("sss")
kernel, _ = MT.load(KDIR + "/atom_kernel.pt")
imgs = {}
for h in range(2):
    seed = 1391000 + 100000 * h
    cfg = D.Config("sss:0", comp, comp["operators"], seed + 1)
    car, med, fx = cfg.car, cfg.medium, cfg.fx
    NP, NB, A, Pm = car.NP, car.NB, med.A, len(med.patches)
    spec, to_object = PC.medium_parts(fx, car)
    op = AtomMediumOperator(car, spec, kernel, to_object, fx.medium["sigma"])
    cam = TransportCamera(fx, car, S["camera_spp_per_half"], seed + 77)
    base, samples = cam.trace()
    s = _source(fx, car, S["packets"], S["launches"], seed + 50, med)
    local = FunctionalField.__new__(FunctionalField)
    local.carrier, local.lattice = car, s.lattice
    local.values = s.values.view(NP, NB, 2401, 3)[med.patches].reshape(-1, 3)
    qw, qa = FunctionalField(car, 5, 11), FunctionalField(car, 5, 11)
    gen = torch.Generator(device="cuda").manual_seed(seed + 555)
    gen_s = torch.Generator(device="cuda").manual_seed(seed + 556)
    L = S["launches"]
    for l in range(L):
        patch, bins, q, flux = local.draw(S["packets"], gen)
        patch = med.patches[patch]
        point, nrm, w = car.rays(patch, bins, q)
        g = rng(len(patch), (seed * 31 + l) & 0x7FFFFFFF)
        pe, we, b, sc = medium_walk(fx, to_dr3(point, mi.Point3f), to_dr3(-w), g, mi.Bool(True))
        pe, we, bt = to_torch3(pe), to_torch3(we), to_torch_rgb(b)
        ok = sc.torch().bool() & torch.isfinite(bt).all(1) & (bt.sum(1) > 0)
        surf = torch.full((int(ok.sum()),), med.spec, dtype=torch.long, device="cuda")
        pa, ba, qe, _ = car.address(surf, pe[ok], we[ok])
        qw.add(pa, ba, qe, flux[ok].to(torch.float64) * bt[ok] / L)
        op._scattered(atom_features(point, nrm, w, to_object), flux, qa, L, gen_s)
        del patch, bins, q, flux, point, nrm, w, pe, we, bt, b, sc
    rows = lambda f: f.values.view(NP, NB, 25, 121, 3)[med.patches].reshape(A, 25, 121, 3).float()
    rW, rA = rows(qw), rows(qa)
    tot = lambda r: r.sum((1, 2))
    sp = lambda r: r.sum(2) / tot(r)[:, None].clamp_min(1e-30)
    an = lambda r: r.sum(1) / tot(r)[:, None].clamp_min(1e-30)
    prod = lambda S_, A_, T_: S_[:, :, None] * A_[:, None] * T_[:, None, None]
    V = {"walk": rW, "atom": rA, "atom_totals_x_walk_marginals": prod(sp(rW), an(rW), tot(rA)),
         "walk_totals_x_atom_marginals": prod(sp(rA), an(rA), tot(rW)),
         "atom_product_own": prod(sp(rA), an(rA), tot(rA)), "walk_product_own": prod(sp(rW), an(rW), tot(rW)),
         "atom_spatial_atom_totals_walk_angular": prod(sp(rA), an(rW), tot(rA)),
         "atom_angular_atom_totals_walk_spatial": prod(sp(rW), an(rA), tot(rA))}
    print("L1 totals atom vs walk:", float((tot(rA) - tot(rW)).abs().sum() / tot(rW).sum()), flush=True)
    for k, r in V.items():
        f = FunctionalField(car, 5, 11)
        f.values.view(NP, NB, 25, 121, 3)[med.patches] = r.view(Pm, NB, 25, 121, 3).to(f.values.dtype)
        imgs.setdefault(k, []).append(D.image(cam.read(samples, f, where="x1"), S["resolution"]))
        del f
    del cfg, cam, base, samples, s, local, qw, qa, rW, rA, V, op
    release_device_memory()
G = "C:/Projects/ReST-GI/results/coflo139/phase_d/"
R = np.load(G + "reference/sss_0_R0.npz")["R0"].astype(np.float64)
g0, g1 = np.load(G + "groups/sss/sss_0_h0.npz"), np.load(G + "groups/sss/sss_0_h1.npz")
m = g0["roi_medium@A"] & g1["roi_medium@A"]
rows_out = []
for k, v in imgs.items():
    a = np.stack(v).astype(np.float64)
    st = SB.debiased(a[0], R[0, 0], a[1], R[1, 0], m)
    e = SB.lum(a.mean(0))[m].sum() / SB.lum(R[:, 0].mean(0))[m].sum()
    print(f"{k:38s} eps {st['eps']:.4f} se {st.get('se', 0):.4f} energy {e:.3f}", flush=True)
    rows_out.append(dict(row=k, eps=st["eps"], se=st.get("se"), energy=e))
if len(sys.argv) > 2:
    import json
    open(sys.argv[2], "w").write(json.dumps(rows_out, indent=1, default=float))
