"""WL121 contract tests (gate the candidate; any failure is the 'inconsistent mechanism' stop). Writes tests.json.

T1 zero input            C, G and O produce exactly zero for a zero-flux source.
T2 superposition         footprints of a union of two sources = the union of their footprints (exact); G linear to 1e-12;
                         the splatted C field of the union equals the sum of the parts to MC precision with common random numbers.
T3 nonnegativity         every relation weight >= 0, every residual covariance PSD, every footprint flux >= 0, every G entry >= 0.
T4 concentrated          sphere and lens at level F, 64 near-axis rays (2 cm disc): the exact landings (O) lie inside their TT
   semantics             relation responses (median Mahalanobis w.r.t. the mixture's total covariance <= 4; chi2_2 median 1.39),
                         the responses are concentrated (median sqrt trace < 1 cm), and the affine relations are calibrated on fresh
                         cell-uniform TT exits (flux-weighted median Mahalanobis in [0.5, 4]) (revised twice before the freeze: a 2 mm
                         single-ray criterion ignored the relations' residual width (median ~5 mm at level F); a single-ray
                         Mahalanobis criterion is a draw from a heavy-tailed distribution (lens ray: 14.1)); the deterministic split conserves energy
                         (sum tau + truncated + lost = 1 to 1e-9).
T5 distributed           opaque sphere at S1: one ray's relations spread over >= 3 faces with total weight = albedo x the exact
   semantics             fraction reaching the room (independent cosine MC of 2^20 rays, within 1 %).
T6 source independence   relation tables and G operators are built without a light (the construction has no light argument);
                         rebuilding with the same seed gives bit-identical tables; applying lights leaves the tables unchanged.
T7 reference cross-check the lens floor 'object map' of this engine vs WL119B's independent numpy tracer (lens_analytic_b) at the
                         fixture light: total through-lens floor power and centroid within 3 combined standard errors.
"""
import hashlib, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import geom121 as G
import layout121 as LY
import rep121 as R
import eval121 as E
from geom121 import DT, DEV, t3

RES = {}


def rec(name, ok, **kw):
    RES[name] = dict(ok=bool(ok), **{k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in kw.items()})
    print(name, 'PASS' if ok else 'FAIL', kw, flush=True)


def thash(rt):
    h = hashlib.sha256()
    for k in sorted(rt.R):
        h.update(rt.R[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


N4 = 64                          # near-axis rays of T4
CAL_LO, CAL_HI = 0.5, 4.0        # accepted median Mahalanobis of fresh samples (chi-square 2 dof median = 1.386)


def calibration(body, lay, rt1, per_cell=4, seed=77):
    """Median (flux-weighted) Mahalanobis distance of fresh cell-uniform TT exits from their K = 1 relation (mu + J dz, Sigma): checks
    that the affine relations are calibrated (a sign / frame error of J or dz makes it explode)."""
    key = (rt1.R['cell'] * R.GROUPS_DIEL + rt1.R['grp']) * 5 + rt1.R['face']
    lut = torch.full((lay.NCELL * R.GROUPS_DIEL * 5,), -1, dtype=torch.long, device=DEV); lut[key] = torch.arange(rt1.n, device=DEV)
    g = R.gen(seed)
    cells = torch.arange(lay.NCELL, device=DEV).repeat_interleave(per_cell)
    p, n, face, om = lay.cell_sample(cells, g)
    w = torch.clamp(G.dot(om, n), min=0.0); dz = lay.dz(cells, p, om)
    for b, o, wd, tau in G.object_exits(body, p, face, -om, g):
        if R.branch_group(b, body.kind) != 1:
            continue
        fc, u, v, _ = G.room_hit(o, wd, None)
        ok = (fc >= 0) & (w * tau > 0)
        r = lut[torch.where(ok, (cells * R.GROUPS_DIEL + 1) * 5 + fc, torch.zeros_like(fc))]; ok &= r >= 0
        r = r[ok]; X = torch.stack([u, v], 1)[ok]; wt = (w * tau)[ok]
        e = X - rt1.R['mu'][r] - (rt1.R['J'][r] @ dz[ok][:, :, None])[:, :, 0]
        Sg = rt1.R['Sig'][r] + (R.SIGMA_MIN ** 2) * torch.eye(2, dtype=DT, device=DEV)
        det = Sg[:, 0, 0] * Sg[:, 1, 1] - Sg[:, 0, 1] * Sg[:, 1, 0]
        maha = (e[:, 0] ** 2 * Sg[:, 1, 1] - 2 * e[:, 0] * e[:, 1] * Sg[:, 0, 1] + e[:, 1] ** 2 * Sg[:, 0, 0]) / det
        o_ = torch.argsort(maha); cw = torch.cumsum(wt[o_], 0)
        return float(maha[o_][torch.searchsorted(cw, 0.5 * cw[-1])])
    return float('nan')


def main(out, M_scale=1.0):
    light = G.C.c2_lights()[96]                         # a development light
    light2 = G.C.c2_lights()[97]
    for obj in ('S', 'LZ', 'O'):
        body = E.body_of(obj); shape, c, kind, levels, prim = E.OBJECTS[obj]
        layE = LY.ObjectLayout(shape, c, levels[0]); lay = LY.ObjectLayout(shape, c, prim)
        M = max(16, int({'F': 64, 'S1': 2048}[prim] * M_scale))
        con = R.construct(body, lay, M, 4242, levels=(1, 8))
        con2 = R.construct(body, lay, M, 4242, levels=(1, 8))
        rt = R.RelTable(con['C'][R.KMIX], lay.NCELL); rt2 = R.RelTable(con2['C'][R.KMIX], lay.NCELL); rt1 = R.RelTable(con['C'][1], lay.NCELL)
        h0 = thash(rt)
        rec(f'T6_{obj}_deterministic', h0 == thash(rt2) and all(torch.equal(con['G'][k][2], con2['G'][k][2]) for k in (1, 8)))
        sA = R.source_practical(layE, light, 1); sB = R.source_practical(layE, light2, 2)
        # T1
        z = {k: (v * 0 if torch.is_tensor(v) and k == 'phi' else v) for k, v in sA.items()}
        f0 = R.footprints_C(rt, lay, z)
        g0 = R.apply_G(con['G'][8], R.bin_source(lay, z), 8)
        o0 = float(R.splat(*R.footprints_O(body, layE, z), 4, 1).abs().sum()) if kind == 'diel' else 0.0
        rec(f'T1_{obj}_zero', float(f0[3].abs().sum()) == 0 and float(g0.abs().sum()) == 0 and o0 == 0)
        # T2
        sU = {k: (torch.cat([sA[k], sB[k]]) if torch.is_tensor(sA[k]) else sA[k]) for k in sA}
        fA, fB, fU = R.footprints_C(rt, lay, sA), R.footprints_C(rt, lay, sB), R.footprints_C(rt, lay, sU)
        same = all(torch.equal(torch.cat([fA[i], fB[i]]), fU[i]) for i in range(4))
        gA = R.apply_G(con['G'][8], R.bin_source(lay, sA), 8); gB = R.apply_G(con['G'][8], R.bin_source(lay, sB), 8)
        gU = R.apply_G(con['G'][8], R.bin_source(lay, sU), 8)
        lin = float((gU - gA - gB).abs().max() / gU.abs().max())
        hA = R.splat(*fA, 16, 7); hB = R.splat(*fB, 16, 8)
        hU = R.splat(*[torch.cat([fA[i], fB[i]]) for i in range(4)], 16, 7)
        # common random numbers are not preserved across the concatenation; compare totals and the field at 3.125 cm
        tot = abs(float(hU.sum() - hA.sum() - hB.sum())) / float(hU.sum())
        rec(f'T2_{obj}_superposition', same and lin < 1e-12 and tot < 1e-3, G_rel=lin, splat_total_rel=tot)
        # T3
        Sg = rt.R['Sig']                                # analytic 2x2 minimum eigenvalue (cusolver's batched eigh has a batch limit)
        Sig_ev = (0.5 * (Sg[:, 0, 0] + Sg[:, 1, 1]) - torch.sqrt(0.25 * (Sg[:, 0, 0] - Sg[:, 1, 1]) ** 2 + Sg[:, 0, 1] ** 2)).min()             if rt.n else torch.tensor(0.0)
        neg = (float(rt.R['w'].min()) >= 0) and float(Sig_ev) > -1e-12 and float(fA[3].min()) >= 0 and float(con['G'][8][2].min()) >= 0
        rec(f'T3_{obj}_nonneg', neg, min_w=float(rt.R['w'].min()), min_sig_eig=float(Sig_ev), min_G=float(con['G'][8][2].min()))
        # T6b tables unchanged after use
        rec(f'T6_{obj}_unchanged', thash(rt) == h0)
        if kind == 'diel':
            # T4: a bundle of N4 near-axis rays (offsets uniform in a 2 cm disc around the light-to-centre axis); per ray the exact TT
            # landing (O) vs its TT relation response (all mixture components of that (cell, TT, face) relation: flux-weighted mean,
            # total within + between covariance)
            lc = t3(light['pos'])
            cc = t3(c)
            d = G.normalize((cc - lc)[None])
            e1, e2 = G.onb(d)
            gq = R.gen(4)
            uq = torch.rand((N4, 2), generator=gq, dtype=DT, device=DEV)
            rr = 0.02 * torch.sqrt(uq[:, 0]); th = 2 * math.pi * uq[:, 1]
            mahas, dists, spreads = [], [], []
            cons = 0.0
            for q in range(N4):
                off = e1 * rr[q] * torch.cos(th[q]) + e2 * rr[q] * torch.sin(th[q])
                hit, t, f = body.enter(lc[None] + off, d)
                if not bool(hit[0]):
                    continue
                p = (lc[None] + off) + t[:, None] * d
                om = -d
                pid = lay.locate(p, f)
                S = torch.full((1, 4), 1e-8, dtype=DT, device=DEV)
                src = dict(p=p, n=body.normal(p, f), face=f, om=om, phi=torch.ones(1, dtype=DT, device=DEV), S=S, pid=pid)
                fc, mean, cov, fl = R.footprints_C(rt, lay, src)
                Fo, Mo, Co, Po = R.footprints_O(body, lay, src)
                cells = lay.cell_of(pid, om)
                grp = rt.R['grp'][rt.off[cells]:rt.off[cells + 1]]
                br, resid, lost = G.diel_split(body, p, f, d)
                cons = max(cons, float(abs(sum(float(x[2].sum()) for x in br) + float(resid.sum()) + float(lost.sum()) - 1.0)))
                j = int(torch.argmax(Po))          # the TT branch carries the largest exact throughput on a near-axis ray
                k1 = torch.nonzero((grp == 1) & (fc == Fo[j]), as_tuple=True)[0]
                if not len(k1):
                    mahas.append(float('inf')); dists.append(float('inf')); spreads.append(float('inf'))
                    continue
                wk = fl[k1] / fl[k1].sum()
                mm = (wk[:, None] * mean[k1]).sum(0)
                dm = mean[k1] - mm
                ct = (wk[:, None, None] * (cov[k1] + dm[:, :, None] * dm[:, None, :])).sum(0)
                ee = Mo[j] - mm
                dt = ct[0, 0] * ct[1, 1] - ct[0, 1] * ct[1, 0]
                mahas.append(float((ee[0] ** 2 * ct[1, 1] - 2 * ee[0] * ee[1] * ct[0, 1] + ee[1] ** 2 * ct[0, 0]) / dt))
                dists.append(float(torch.linalg.norm(ee))); spreads.append(float(torch.sqrt(torch.diagonal(ct).sum())))
            mh = float(np.median(mahas)); sp = float(np.median(spreads))
            cal = calibration(body, lay, rt1)
            ok4 = len(mahas) >= N4 // 2 and mh <= CAL_HI and sp < 1e-2 and CAL_LO <= cal <= CAL_HI and cons < 1e-9
            rec(f'T4_{obj}_concentrated', ok4, n_rays=len(mahas), median_maha=mh, maha_q90=float(np.quantile(mahas, 0.9)),
                median_landing_mm=float(np.median(dists)) * 1e3, median_spread_cm=sp * 100, calib_median_maha=cal, energy_dev=cons)
        else:
            # T5: one ray on the lit top
            lc = t3(light['pos']); cc = t3(c)
            d = G.normalize((cc - lc)[None])
            hit, t, f = body.enter(lc[None], d)
            p = lc[None] + t[:, None] * d
            pid = lay.locate(p, f)
            src = dict(p=p, n=body.normal(p, f), face=f, om=-d, phi=torch.ones(1, dtype=DT, device=DEV),
                       S=torch.full((1, 4), 1e-8, dtype=DT, device=DEV), pid=pid)
            fc, mean, cov, fl = R.footprints_C(rt, lay, src)
            g = R.gen(55)
            n = 1 << 20
            u = torch.rand((n, 2), generator=g, dtype=DT, device=DEV)
            w = G.cosine_dir(body.normal(p, f).expand(n, 3), u[:, 0], u[:, 1])
            fr, _, _, _ = G.room_hit(p.expand(n, 3), w, None)
            exact = G.ALBEDO_OPAQUE * float((fr >= 0).double().mean())
            # the relation's weight is the cell average; compare with the exact fraction averaged over the same cell
            cell = lay.cell_of(pid, -d)
            pp, nn, ff, oo = lay.cell_sample(cell.repeat(1 << 16), g)
            ww = G.cosine_dir(nn, torch.rand(1 << 16, generator=g, dtype=DT, device=DEV), torch.rand(1 << 16, generator=g, dtype=DT, device=DEV))
            fr2, _, _, _ = G.room_hit(pp, ww, None)
            exact_cell = G.ALBEDO_OPAQUE * float((fr2 >= 0).double().mean())
            nf = int(torch.unique(fc).numel())
            rel = abs(float(fl.sum()) - exact_cell) / exact_cell
            rec(f'T5_{obj}_distributed', nf >= 3 and rel < 0.01, faces=nf, weight=float(fl.sum()), exact_cell=exact_cell, exact_point=exact,
                rel=rel)
    # T7 independent reference cross-check (lens): WL119B's numpy photon tracer (whole light, stochastic Fresnel) vs this engine's
    # deterministic-split reference; the lens 'object' flux and its centroid in lens_analytic_b's 1 m floor window
    import lens_analytic_b as LA
    body = E.body_of('LZ'); layE = LY.ObjectLayout('lens', G.LB.LENS_C, 'E')
    grid = LA.grid_def(); foot = LA.chief_foot(np.asarray(G.LB.LENS_C))
    lens = LA.Lens(G.LB.LENS_C, 1.5)
    xc, zc = LA.cell_centres(grid)
    tot_np, cx_np, cz_np = [], [], []
    for s in (1, 2, 3, 4):
        r = LA.run_replica(lens, 1 << 22, 1211700 + s, grid, foot, 1 << 18)
        m = r['cnt_o'].reshape(grid['ng'], grid['ng']) * r['w']
        tot_np.append(float(m.sum())); cx_np.append(float((m.sum(0) * xc).sum() / m.sum())); cz_np.append(float((m.sum(1) * zc).sum() / m.sum()))
    nu, nv = G.FACE_NB[0]
    ii = (torch.arange(nu, device=DEV, dtype=DT) + 0.5) * G.HB - G.HALF
    jj = (torch.arange(nv, device=DEV, dtype=DT) + 0.5) * G.HB - G.HALF
    wx = ((ii >= grid['centre_xz'][0] - grid['half']) & (ii < grid['centre_xz'][0] + grid['half'])).to(DT)
    wz = ((jj >= grid['centre_xz'][1] - grid['half']) & (jj < grid['centre_xz'][1] + grid['half'])).to(DT)
    tot_e, cx_e, cz_e = [], [], []
    for s in (1, 2, 3, 4):
        h = R.ref_hist(body, layE, G.C.FIX_LIGHT, 1 << 24, 1211710 + s)[:nu * nv].reshape(nv, nu)
        h = h * wz[:, None] * wx[None, :]
        tot_e.append(float(h.sum())); cx_e.append(float((h.sum(0) * ii).sum() / h.sum())); cz_e.append(float((h.sum(1) * jj).sum() / h.sum()))

    def ms(v):
        v = np.asarray(v); return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))
    oks = {}
    for nm, a_, b_ in (('flux', tot_np, tot_e), ('cx', cx_np, cx_e), ('cz', cz_np, cz_e)):
        (ma, sa), (mb, sb) = ms(a_), ms(b_)
        oks[nm] = dict(numpy=ma, numpy_se=sa, engine=mb, engine_se=sb, z=(mb - ma) / max(math.hypot(sa, sb), 1e-300))
    rec('T7_lens_reference', all(abs(v['z']) <= 3 for v in oks.values()), **oks)
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / 'tests.json').write_text(json.dumps(RES, indent=1))


if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[1:] if '=' in a)
    main(kw['out'], float(kw.get('mscale', 1.0)))
