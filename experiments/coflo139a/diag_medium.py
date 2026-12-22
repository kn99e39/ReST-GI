"""WL139A development diagnostic (not evidence): attribution of the WL139 Phase D sss medium-boundary error.

At camera first hits on the medium boundary (x1) CoFLO reads the medium's outgoing states. This reads, through the
same camera records of sss:0 pose A, two halves each:

  qS, qB        learned scattered term M_scat[s] and sampled ballistic term M_ball[s] of the production source s
  phys_q        physical light-traced b_1 (same lattice)                       -> representation + readout of n = 1
  hyb_profile   phys_q's within-address profile x the learned address totals   -> does the exit profile carry it?
  hyb_total     the learned within-address profile x phys_q's address totals   -> do the address totals carry it?
  phys_Y2, phys_Yh, phys_b6                                                    -> n = 2, n >= 3 and the order-6
                                                                                  share missing at medium pixels
The scores are against the Phase D references R0 (results/coflo139/phase_d/reference/sss_0_R0.npz) on the Phase D
medium ROI. Seeds differ from every Phase D seed.

  python experiments/coflo139a/diag_medium.py run  OUT
  python experiments/coflo139a/diag_medium.py score OUT
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "experiments/coflo139"), str(ROOT / "experiments/ecro_d01b")]

VIEW = "sss:0"
# dev kernel configurations (v2: wider, deeper bin / node heads with Fourier position features; patch size ~0.17)
KCFG = {1: {}, 2: dict(node_hidden=256, node_layers=3, fourier=4, scale=0.17),
        3: dict(node_hidden=256, node_layers=3, fourier=4, scale=0.17, angular_given_spatial=True),
        4: dict(node_hidden=256, node_layers=3, fourier=4, scale=0.17, angular_given_spatial="exit"),
        5: dict(node_hidden=256, node_layers=3, fourier=4, scale=0.17, angular_given_spatial="exit_pair"),
        6: dict(node_hidden=256, node_layers=3, fourier=4, scale=0.17, angular_given_spatial="exit", spatial_fine=16)}
SEED = 1391000


def run(out):
    import torch
    import phase_d as D
    from coflo.physical.interop import release_device_memory
    from coflo.rendering.transport_camera import TransportCamera
    from coflo.training.targets import probe_states
    from coflo.transport.compose import _source
    from coflo.transport.field import FunctionalField

    out.mkdir(parents=True, exist_ok=True)
    S = D.S
    comp = D.components("sss")
    ops = comp["operators"]
    res = S["resolution"]
    for h in range(2):
        f_out = out / f"sss_0_h{h}.npz"
        if f_out.exists():
            continue
        seed = SEED + 100000 * h
        t = {}
        t0 = time.time()
        cfg = D.Config(VIEW, comp, ops, seed + 1)
        car, med = cfg.car, cfg.medium
        cam = TransportCamera(cfg.fx, car, S["camera_spp_per_half"], seed + 77)
        base, samples = cam.trace()
        t["trace"] = time.time() - t0
        imgs = {}
        x1 = lambda f: D.image(cam.read(samples, f, where="x1"), res)
        NP, NB = car.NP, car.NB

        def rows(f):
            return f.values.view(NP, NB, -1, 3)[med.patches].clone()

        def from_rows(r):
            f = FunctionalField(car, 5, 11)
            f.values.view(NP, NB, -1, 3)[med.patches] = r.to(f.values.dtype)
            return f

        t0 = time.time()
        s = _source(cfg.fx, car, S["packets"], S["launches"], seed + 50, med)
        qS = FunctionalField(car, 5, 11)
        med.scattered(s, qS)
        imgs["qS"] = x1(qS)
        rS = rows(qS)
        del qS
        qB = FunctionalField(car, 5, 11)
        med.ballistic(cfg.fx, s, qB, launches=S["launches"], packets=S["packets"], seed=seed + 57)
        imgs["qB"] = x1(qB)
        rL = rS + rows(qB)
        del qB, s, rS
        release_device_memory()
        t["learned_q"] = time.time() - t0
        t0 = time.time()
        phys = {"q": FunctionalField(car, 5, 11)}
        probe_states(cfg.fx, car, phys, 6, S["packets"], S["launches"], seed + 900)
        imgs["phys_q"] = x1(phys["q"])
        rP = rows(phys["q"])
        del phys
        release_device_memory()
        t["phys_q"] = time.time() - t0
        tot = lambda r: r.sum(2, keepdim=True)                       # address totals over the within-address nodes
        prof = lambda r: r / tot(r).where(tot(r).abs() > 0, torch.ones_like(tot(r)))
        for name, r in (("hyb_profile", prof(rP) * tot(rL)), ("hyb_total", prof(rL) * tot(rP))):
            f = from_rows(r)
            imgs[name] = x1(f)
            del f
        addr = dict(learned=tot(rL).sum((0, 1, 2)).cpu().tolist(), phys=tot(rP).sum((0, 1, 2)).cpu().tolist())
        del rL, rP
        release_device_memory()
        for k in ("Y2", "Yh", "b6"):
            t0 = time.time()
            phys = {k: FunctionalField(car, 5, 11)}
            probe_states(cfg.fx, car, phys, 6, S["packets"], S["launches"], seed + 910 + len(k))
            imgs[f"phys_{k}"] = x1(phys[k])
            del phys
            release_device_memory()
            t[f"phys_{k}"] = time.time() - t0
        np.savez_compressed(f_out, **imgs)
        (out / f"sss_0_h{h}.json").write_text(json.dumps(dict(timing=t, address_totals=addr, seed=seed), indent=1))
        print(json.dumps(dict(half=h, timing=t, address_totals=addr)), flush=True)
        del cfg, cam, base, samples
        release_device_memory()


def split(out):
    """Which part of the within-address exit profile: the learned q with its spatial marginal (5 x 5 nodes) or its
    angular marginal (11 x 11 nodes) moved onto the physical one, address totals kept learned."""
    import torch
    import phase_d as D
    from coflo.physical.interop import release_device_memory
    from coflo.rendering.transport_camera import TransportCamera
    from coflo.training.targets import probe_states
    from coflo.transport.compose import _source
    from coflo.transport.field import FunctionalField

    S, comp = D.S, D.components("sss")
    res = S["resolution"]
    for h in range(2):
        f_out = out / f"split_h{h}.npz"
        if f_out.exists() and "hyb_prod" in np.load(f_out).files:
            continue
        seed = SEED + 100000 * h                     # the same seeds as run(): the same s, q and camera records
        cfg = D.Config(VIEW, comp, comp["operators"], seed + 1)
        car, med = cfg.car, cfg.medium
        NP, NB = car.NP, car.NB
        cam = TransportCamera(cfg.fx, car, S["camera_spp_per_half"], seed + 77)
        base, samples = cam.trace()
        rows = lambda f: f.values.view(NP, NB, 25, 121, 3)[med.patches].clone()
        s = _source(cfg.fx, car, S["packets"], S["launches"], seed + 50, med)
        q = FunctionalField(car, 5, 11)
        med(s, q, adapter=cfg.fx, launches=S["launches"], packets=S["packets"], seed=seed + 57)
        rL = rows(q)
        del q, s
        phys = {"q": FunctionalField(car, 5, 11)}
        probe_states(cfg.fx, car, phys, 6, S["packets"], S["launches"], seed + 900)
        rP = rows(phys["q"])
        del phys
        release_device_memory()
        safe = lambda x: x.where(x.abs() > 0, torch.ones_like(x))
        imgs = {}
        variants = {
            "sp": rL * (rP.sum(3, keepdim=True) / safe(rP.sum((2, 3), keepdim=True)))
                     / safe(rL.sum(3, keepdim=True) / safe(rL.sum((2, 3), keepdim=True))),
            "ang": rL * (rP.sum(2, keepdim=True) / safe(rP.sum((2, 3), keepdim=True)))
                      / safe(rL.sum(2, keepdim=True) / safe(rL.sum((2, 3), keepdim=True))),
            # product of the physical spatial and angular marginals (no within-address correlation), learned totals
            "prod": rP.sum(3, keepdim=True) * rP.sum(2, keepdim=True) / safe(rP.sum((2, 3), keepdim=True)) ** 2
                    * rL.sum((2, 3), keepdim=True),
            # physical spatial marginal x the learned angular marginal (exit-address-only angular shape)
            "sp_angL": rP.sum(3, keepdim=True) / safe(rP.sum((2, 3), keepdim=True))
                       * rL.sum(2, keepdim=True) / safe(rL.sum((2, 3), keepdim=True)) * rL.sum((2, 3), keepdim=True),
        }
        for name, r in variants.items():
            f = FunctionalField(car, 5, 11)
            f.values.view(NP, NB, 25, 121, 3)[med.patches] = r.to(f.values.dtype)
            imgs[f"hyb_{name}"] = D.image(cam.read(samples, f, where="x1"), res)
            del f
        # entry-independence check: how much of the physical spatial profile varies with the light, measured as the
        # spread of the per-address spatial marginals around the learned ones (luminance weights)
        w = torch.tensor([.2126, .7152, .0722], device=rL.device, dtype=rL.dtype)
        sl, sp = (rL.sum(3) * w).sum(-1), (rP.sum(3) * w).sum(-1)       # [P_m, NB, 25]
        nl, np_ = sl / safe(sl.sum(-1, keepdim=True)), sp / safe(sp.sum(-1, keepdim=True))
        mass = sp.sum(-1)
        tv = (.5 * (nl - np_).abs().sum(-1) * mass).sum() / mass.sum()
        np.savez_compressed(f_out, **imgs)
        (out / f"split_h{h}.json").write_text(json.dumps(dict(spatial_tv_flux_weighted=float(tv)), indent=1))
        print(json.dumps(dict(half=h, spatial_tv_flux_weighted=float(tv))), flush=True)
        del cfg, cam, base, samples, rL, rP
        release_device_memory()


def oracle(out, refreshes=4, per_address=4096, light=False):
    """Ceiling of the entry-conditioned profile structure (MediumOperator.set_conditioned_profiles): the spatial and
    angular tables taken from physical walk statistics (no network), applied with the WL139 kernel's K0 and totals."""
    import torch
    import phase_d as D
    from coflo.physical.interop import release_device_memory
    from coflo.rendering.transport_camera import TransportCamera
    from conditioned import profile_statistics, set_conditioned_profiles, scattered_conditioned
    from coflo.transport.compose import _source
    from coflo.transport.field import FunctionalField

    S, comp = D.S, D.components("sss")
    res = S["resolution"]
    for h in range(2):
        f_out = out / f"oracle_h{h}.npz"
        if f_out.exists():
            continue
        seed = SEED + 100000 * h
        cfg = D.Config(VIEW, comp, comp["operators"], seed + 1)
        car, med = cfg.car, cfg.medium
        t0 = time.time()
        Tsp = Tang = None
        toward = None
        if light:                                    # diagnostic only: entries from the scene's light direction
            lp = torch.tensor(cfg.fx.light_list[0]["pos"], dtype=torch.float64, device="cuda")
            toward = lambda x: torch.nn.functional.normalize(lp[None] - x, dim=-1)
        for r in range(refreshes):
            a, b = profile_statistics(cfg.fx, car, med.spec, med.patches, per_address, seed + 3000 + r,
                                      entry_direction=toward, moments=True)
            Tsp, Tang = (a, b) if Tsp is None else (Tsp + a, Tang + b)
            del a, b
        t_stats = time.time() - t0

        def norm(T):
            """[P, A, n, M, 3] walk sums -> per unit flux p -> a': m = 0 normalised over the nodes, m >= 1 the
            first-order response to the entry moments (x 12, the inverse variance of a uniform coordinate)."""
            s = T[:, :, :, :1].sum(2, keepdim=True)
            u = torch.where(s > 0, T / s.clamp_min(1e-30), torch.zeros_like(T))
            u[:, :, :, 1:] *= 12.
            u[:, :, :, :1] = torch.where(s > 0, u[:, :, :, :1], torch.full_like(u[:, :, :, :1], 1. / T.shape[2]))
            return u
        Tsp, Tang = norm(Tsp), norm(Tang)
        cam = TransportCamera(cfg.fx, car, S["camera_spp_per_half"], seed + 77)
        base, samples = cam.trace()
        s = _source(cfg.fx, car, S["packets"], S["launches"], seed + 50, med)
        imgs = {}
        for name, M in (("cond_exit_address", 1), ("cond_exit_address_moments", 5)):
            set_conditioned_profiles(med, Tsp[:, :, :, :M].contiguous(), Tang[:, :, :, :M].contiguous())
            q = FunctionalField(car, 5, 11)
            scattered_conditioned(med, s, q)
            imgs[name] = D.image(cam.read(samples, q, where="x1"), res)
            del q
            med.conditioned = None
            release_device_memory()
        del Tang, Tsp
        med.conditioned = None
        release_device_memory()
        np.savez_compressed(f_out, **imgs)
        print(json.dumps(dict(half=h, stats_s=t_stats)), flush=True)
        del cfg, cam, base, samples, s
        release_device_memory()


def train_atom(out, steps=20000, walks=1 << 22, refresh=500, batch=32768, seed=1391500, v=1):
    """Dev training of the atom-level kernel (WL139A decision 2) on the WL139 kernel's fixture (WL100 train row 0,
    lighting 0)."""
    import phase_c as PC
    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.training import medium_training as MT
    out.mkdir(parents=True, exist_ok=True)
    fx = PC.tour("sss")
    car = SurfaceCarrier(fx.specs, device="cuda")
    spec, to_object = PC.medium_parts(fx, car)
    hist = []
    log = lambda h: (hist.append(h), print(json.dumps(h), flush=True))
    t0 = time.time()
    kernel, history = MT.train_atom_kernel(fx, car, spec, to_object, steps=steps, seed=seed, walks=walks,
                                           refresh=refresh, batch=batch, log=log, kernel_config=KCFG[v])
    MT.save(kernel, out / "atom_kernel.pt", dict(steps=steps, seed=seed, walks=walks, refresh=refresh, batch=batch, v=v,
                                                 fixture="WL100 sss train row 0, lighting 0"))
    (out / "atom_history.json").write_text(json.dumps(history))
    print(json.dumps(dict(train_s=time.time() - t0)), flush=True)


def atom(out, kernel_dir=None, launches=None, packets=None, product=0):
    """Learned atom-level M_scat (and the shared-atom M_ball) on the production source s at x1, two halves."""
    import torch
    import phase_d as D
    import phase_c as PC
    from coflo.physical.interop import release_device_memory
    from coflo.rendering.transport_camera import TransportCamera
    from coflo.training import medium_training as MT
    from coflo.transport.compose import _source
    from coflo.transport.field import FunctionalField
    from coflo.transport.medium import AtomMediumOperator
    S, comp = D.S, D.components("sss")
    res = S["resolution"]
    kernel, _ = MT.load(Path(kernel_dir or out) / "atom_kernel.pt")
    L, Pk = int(launches or S["launches"]), int(packets or S["packets"])
    for h in range(2):
        f_out = out / f"atom_h{h}.npz"
        if f_out.exists():
            continue
        seed = SEED + 100000 * h
        cfg = D.Config(VIEW, comp, comp["operators"], seed + 1)
        car = cfg.car
        spec, to_object = PC.medium_parts(cfg.fx, car)
        op = AtomMediumOperator(car, spec, kernel, to_object, cfg.fx.medium["sigma"], address_product=bool(product))
        cam = TransportCamera(cfg.fx, car, S["camera_spp_per_half"], seed + 77)
        base, samples = cam.trace()
        s = _source(cfg.fx, car, S["packets"], S["launches"], seed + 50, cfg.medium)
        imgs, secs = {}, {}
        for name, terms in (("atom_qS", ("scattered",)), ("atom_qB", ("ballistic",))):
            q = FunctionalField(car, 5, 11)
            torch.cuda.synchronize(); t0 = time.time()
            op(s, q, adapter=cfg.fx, launches=L, packets=Pk, seed=seed + 57, terms=terms)
            torch.cuda.synchronize(); secs[name] = time.time() - t0
            imgs[name] = D.image(cam.read(samples, q, where="x1"), res)
            del q
            release_device_memory()
        np.savez_compressed(f_out, **imgs)
        print(json.dumps(dict(half=h, seconds=secs)), flush=True)
        del cfg, cam, base, samples, s, op
        release_device_memory()


def score(out):
    import stats_b as SB
    G = ROOT / "results/coflo139/phase_d"
    z = [np.load(out / f"sss_0_h{h}.npz") for h in range(2)]
    g = [np.load(G / f"groups/sss/sss_0_h{h}.npz") for h in range(2)]
    R = np.load(G / "reference/sss_0_R0.npz")["R0"].astype(np.float64)      # [2, 3 (n1, n2, n3p), H, W, 3]
    m = g[0]["roi_medium@A"] & g[1]["roi_medium@A"]
    A = lambda k: np.stack([z[0][k], z[1][k]]).astype(np.float64)
    prod = np.stack([g[0]["prod@A"], g[1]["prod@A"]]).astype(np.float64)
    rows = []

    def row(name, a, r):
        st = SB.debiased(a[0], r[0], a[1], r[1], m)
        e = SB.lum(a.mean(0))[m].sum() / SB.lum(r.mean(0))[m].sum()
        rows.append(dict(row=name, eps=st["eps"], se=st.get("se"), n_eff=st.get("n_eff"), energy=e,
                         verdict=SB.three_state(st["eps"], st.get("se"), .05, st.get("n_eff"), se_max=.015)))

    qL = A("qS") + A("qB")
    row("n1: Phase D production vs R0", prod[:, 0], R[:, 0])
    row("n1: learned q (qS + qB) vs R0", qL, R[:, 0])
    row("n1: physical q vs R0", A("phys_q"), R[:, 0])
    row("n1: learned q vs physical q", qL, A("phys_q"))
    row("n1: phys profile x learned totals vs R0", A("hyb_profile"), R[:, 0])
    row("n1: learned profile x phys totals vs R0", A("hyb_total"), R[:, 0])
    row("n1: ballistic share qB / physical q (energy only)", A("qB"), A("phys_q"))
    if (out / "split_h1.npz").exists():
        zs = [np.load(out / f"split_h{h}.npz") for h in range(2)]
        B = lambda k: np.stack([zs[0][k], zs[1][k]]).astype(np.float64)
        row("n1: learned q, spatial marginal from physical", B("hyb_sp"), R[:, 0])
        row("n1: learned q, angular marginal from physical", B("hyb_ang"), R[:, 0])
        if "hyb_prod" in zs[0].files:
            row("n1: physical spatial x physical angular marginal", B("hyb_prod"), R[:, 0])
            row("n1: physical spatial x learned angular marginal", B("hyb_sp_angL"), R[:, 0])
    if (out / "oracle_h1.npz").exists():
        zo = [np.load(out / f"oracle_h{h}.npz") for h in range(2)]
        O = lambda k: np.stack([zo[0][k], zo[1][k]]).astype(np.float64)
        row("n1: entry-patch x exit-address tables (walks) vs R0", O("cond_exit_address"), R[:, 0])
        if "cond_exit_address_moments" in zo[0].files:
            row("n1: same + first entry-moment terms vs R0", O("cond_exit_address_moments"), R[:, 0])
    if (out / "atom_h1.npz").exists():
        za = [np.load(out / f"atom_h{h}.npz") for h in range(2)]
        T = lambda k: np.stack([za[0][k], za[1][k]]).astype(np.float64)
        row("n1: atom-level M_scat + M_ball vs R0", T("atom_qS") + T("atom_qB"), R[:, 0])
        row("n1: atom-level vs physical q", T("atom_qS") + T("atom_qB"), A("phys_q"))
    row("n2: physical Y2 vs R0", A("phys_Y2"), R[:, 1])
    row("n2: Phase D production vs physical Y2", prod[:, 1], A("phys_Y2"))
    row("n3p: physical Yh (3..5) vs R0 (3..6)", A("phys_Yh"), R[:, 2])
    row("n3p: physical Yh + b6 vs R0", A("phys_Yh") + A("phys_b6"), R[:, 2])
    row("n3p: Phase D production vs physical Yh", prod[:, 2], A("phys_Yh"))
    for r in rows:
        print(f"{r['row']:52s} eps {r['eps']:.4f} se {r['se'] if r['se'] is None else round(r['se'], 4)} "
              f"n_eff {r['n_eff'] if r['n_eff'] is None else round(r['n_eff'])} energy {r['energy']:.3f} {r['verdict']}")
    (out / "scores.json").write_text(json.dumps(rows, indent=1, default=float))


if __name__ == "__main__":
    kw = dict(a.split("=") for a in sys.argv[3:])
    kw = {k: (v == "1" if k == "light" else v if k == "kernel_dir" else int(v)) for k, v in kw.items()}
    {"run": run, "split": split, "oracle": oracle, "score": score, "train_atom": train_atom, "atom": atom}[sys.argv[1]](Path(sys.argv[2]), **kw)
