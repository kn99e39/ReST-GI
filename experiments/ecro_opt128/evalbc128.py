"""WL128 Stage B / C evaluation harness: every arm on one (placement, source) configuration with paired light atoms, receiver maps by
family in two independent halves, and the frozen metric set.

Metrics of an arm A against the oracle B0 (both [2 halves, NFAM + 1, NBIN, 3]; estimate = mean of halves):
  flux_rel      (sum A - sum B0) / sum B0 over all families (RGB summed)
  fam_rel[f]    per family, reported for families with oracle share >= 2 %
  L1[s]         sum |A - B0| / sum B0 at receiver scale s (cm) over the five room faces (families summed, RGB summed)
  noise[s]      half-difference noise of the difference field: sum |d_0 - d_1| / 2 / sum B0, d_h = A_h - B0_h (paired or not)
  bias[s]       sqrt(max(L1^2 - noise^2, 0))  -- the discrepancy not explained by Monte Carlo noise
  core_capture  flux of A inside the oracle's core (smallest set of 0.78 cm bins holding 50 % of the oracle flux) / oracle core flux
  fam_bias3     per-family bias at 3.125 cm
  place[f]      per family (share >= 5 %), on the face holding most of its oracle flux: centroid displacement [cm] and spread ratio
"""
import json, math, time
import numpy as np
import torch

import optics128 as O
import ports128 as P
import scene128 as S
import arms128 as A
import learn128 as L

DT, DEV = O.DT, O.DEV
SCALES = (0.78125, 1.5625, 3.125, 6.25, 25.0)


def zero_maps():
    return torch.zeros((2, S.NFAM + 1, S.NBIN, 3), dtype=DT, device=DEV)


def run_config(pl, lt, n_half, seed, arms, nets=None, tables=None, batch=1 << 18, src='light', beam=None, log=None):
    """Returns {arm: maps [2, NFAM + 1, NBIN, 3] (float32, CPU)} and per-arm ledgers / timings."""
    nets = nets or {}; tables = tables or {}
    res = {a: zero_maps() for a in arms}
    info = {a: {'seconds': 0.0} for a in arms}
    lat = {'SRC': P.Lattice(*A.SRC), 'SRCF': P.Lattice(*A.SRCF), 'OUT': P.Lattice(*A.OUT), 'OUTF': P.Lattice(*A.OUTF),
           'INT': P.Lattice(*A.OUT), 'INTF': P.Lattice(*A.OUTF)}
    bases = [a.split('_')[0] for a in arms]
    need_alpha = {'SRC': any(b in ('B0a', 'C4a', 'C3a', 'C2a') for b in bases), 'SRCF': any(b in ('B0af', 'C3af', 'C2af') for b in bases)}
    for h in range(2):
        g = torch.Generator(device=DEV); g.manual_seed(int(seed) * 2 + h)
        ga = torch.Generator(device=DEV); ga.manual_seed(int(seed) * 2 + h + 7_000_001)
        sinks = {}
        for a in arms:
            lt_lat = lat['OUT'] if a.startswith('B3') and not a.startswith('B3f') else (lat['OUTF'] if a.startswith('B3f') else
                     (lat['OUT'] if a.startswith('C2a') else None))
            sinks[a] = A.Sink(pl, lt, res[a][h], lt_lat)
        alpha = {k: torch.zeros((pl.ports.NP * P.NB * lat[k].per, 3), dtype=DT, device=DEV) for k in ('SRC', 'SRCF') if need_alpha[k]}
        sstate = torch.zeros((pl.ports.NP * P.NB, 3), dtype=DT, device=DEV)
        done = 0
        while done < n_half:
            nb = min(batch, n_half - done)
            if src == 'light':
                Pb, f, d_in, flux = S.atoms(pl, lt, nb, g)
            else:
                Pb, f, d_in, flux = S.beam_atoms(pl, beam, nb, g)
            flux = flux * (nb / n_half)
            for k in alpha:
                if need_alpha[k]:
                    alpha[k] += A.encode_source(pl, lat[k], Pb, f, d_in, flux)
            sstate += A.scalar_source(pl, Pb, f, d_in, flux)
            snap = None
            for a in arms:
                t0 = time.time()
                base = a.split('_')[0]
                if base in ('B0', 'B3', 'B3f'):
                    if a == 'B0':
                        snap = ga.get_state()                                    # C0 replays B0's random stream (paired)
                    A.arm_b0(pl, sinks[a], Pb, f, d_in, flux, ga)
                elif base == 'C0':
                    # physical capacity of the KB-branch response, paired with B0: the rough-interface samples are drawn in
                    # branch order, so a KB-truncated replay of B0's stream differs from B0 only by the truncated branches
                    gc = torch.Generator(device=DEV)
                    if snap is not None:
                        gc.set_state(snap)
                    else:
                        gc.manual_seed(int(seed) * 2 + h + 9_000_001)
                    A.arm_b0(pl, sinks[a], Pb, f, d_in, flux, gc, kmax=A.KB)
                elif base == 'C4':
                    A.arm_c4(pl, sinks[a], Pb, f, d_in, flux, ga)
                elif base in ('B2', 'B2f'):
                    led = A.arm_b2(pl, sinks[a], lat['INT' if base == 'B2' else 'INTF'], Pb, f, d_in, flux, ga, n_per_unit=nb)
                    for key in ('input', 'exit', 'absorbed', 'masked', 'lost', 'truncated'):
                        info[a].setdefault(key, torch.zeros(3, dtype=DT, device=DEV))
                        info[a][key] = info[a][key] + led[key]
                    info[a]['orders'] = max(info[a].get('orders', 0), led['orders'])
                elif base in ('B4', 'B4f'):
                    tables[base].eval(sinks[a], Pb, f, d_in, flux)
                elif base.startswith('C3') and not base.startswith('C3a'):
                    nets[a].eval(sinks[a], Pb, f, d_in, flux, ga)
                torch.cuda.synchronize(); info[a]['seconds'] += time.time() - t0
            done += nb
        # source-encoded (alpha-fed) arms: decode the H2 functional source and feed the response
        for a in arms:
            base = a.split('_')[0]
            t0 = time.time()
            if base in ('B0a', 'B0af', 'C4a') or base.startswith(('C3a', 'C2a')):
                key = 'SRCF' if base in ('B0af', 'C3af', 'C2af') else 'SRC'
                dn = 0
                while dn < n_half:
                    nb = min(batch, n_half - dn)
                    Pq, fq, dq, flq = A.decode_source(pl, lat[key], alpha[key], nb, ga)
                    flq = flq * (nb / n_half)
                    if base in ('B0a', 'B0af'):
                        A.arm_b0(pl, sinks[a], Pq, fq, dq, flq, ga)
                    elif base == 'C4a':
                        A.arm_c4(pl, sinks[a], Pq, fq, dq, flq, ga)
                    else:
                        nets[a].eval(sinks[a], Pq, fq, dq, flq, ga)
                    dn += nb
            elif base == 'C1':
                b = tables['C1'].apply(sstate)
                tables['C1'].fly(sinks[a], b, n_half, ga)
            sinks[a].flush(n_half, ga)
            torch.cuda.synchronize(); info[a]['seconds'] += time.time() - t0
    for a in arms:
        if 'truncated' in info[a]:
            L = info[a]
            # composition ledger closure: input = exit + absorbed + masked + lost + truncated (both halves). The lattice resampling
            # draws by channel-summed flux, so the channel sum is conserved exactly per realisation; per channel it is unbiased
            # resampling (reported separately as closure_rel_rgb).
            r3 = L['input'] - L['exit'] - L['absorbed'] - L['masked'] - L['lost'] - L['truncated']
            info[a]['closure_rel'] = float(r3.sum().abs() / L['input'].sum().abs().clamp(min=1e-30))
            info[a]['closure_rel_rgb'] = (r3.abs() / L['input'].abs().clamp(min=1e-30)).cpu().numpy().tolist()
            for key in ('input', 'exit', 'absorbed', 'masked', 'lost', 'truncated'):
                info[a][key] = info[a][key].cpu().numpy().tolist()
    return {a: res[a].float().cpu() for a in arms}, info


# ------------------------------------------------------------------------------------------------ metrics
def core_mask(ref, frac=0.5):
    v = ref.sum(-1)
    s, idx = torch.sort(v, descending=True)
    c = torch.cumsum(s, 0)
    k = int(torch.searchsorted(c, frac * c[-1])) + 1
    m = torch.zeros_like(v, dtype=torch.bool); m[idx[:k]] = True
    return m, k


def metrics(Am, Rm):
    """Am, Rm: [2, NFAM + 1, NBIN, 3] float (CPU or GPU)."""
    Am = Am.double().to(DEV); Rm = Rm.double().to(DEV)
    a = Am.mean(0); r = Rm.mean(0)
    at = a[:S.NFAM].sum(0); rt = r[:S.NFAM].sum(0)
    tot = float(rt.sum())
    out = {'flux_rel': float(at.sum()) / tot - 1}
    share = [float(r[k].sum()) / tot for k in range(S.NFAM)]
    out['fam_share'] = share
    out['fam_rel'] = [float(a[k].sum()) / float(r[k].sum()) - 1 if share[k] >= 0.02 else None for k in range(S.NFAM)]
    out['tir_share'] = float(r[S.NFAM].sum()) / tot
    out['tir_rel'] = float(a[S.NFAM].sum()) / max(float(r[S.NFAM].sum()), 1e-30) - 1 if out['tir_share'] >= 0.02 else None
    d0 = Am[0, :S.NFAM].sum(0) - Rm[0, :S.NFAM].sum(0); d1 = Am[1, :S.NFAM].sum(0) - Rm[1, :S.NFAM].sum(0)
    for s in SCALES:
        f = S.scale_factor(s)
        dm = S.flat_pool((d0 + d1) / 2, f).sum(-1); dd = S.flat_pool(d0 - d1, f).sum(-1)
        rr = float(S.flat_pool(rt, f).sum())
        L1 = float(dm.abs().sum()) / rr; nz = float(dd.abs().sum()) / 2 / rr
        out[f'L1_{s}'] = L1; out[f'noise_{s}'] = nz; out[f'bias_{s}'] = math.sqrt(max(L1 * L1 - nz * nz, 0.0))
    cm, k = core_mask(rt)
    out['core_capture'] = float(at.sum(-1)[cm].sum()) / float(rt.sum(-1)[cm].sum()); out['core_bins'] = k
    fb = []
    for k in range(S.NFAM):
        if share[k] < 0.02:
            fb.append(None); continue
        f3 = S.scale_factor(3.125)
        e0 = Am[0, k] - Rm[0, k]; e1 = Am[1, k] - Rm[1, k]
        dm = S.flat_pool((e0 + e1) / 2, f3).sum(-1); dd = S.flat_pool(e0 - e1, f3).sum(-1)
        rr = float(r[k].sum())
        L1 = float(dm.abs().sum()) / rr; nz = float(dd.abs().sum()) / 2 / rr
        fb.append(math.sqrt(max(L1 * L1 - nz * nz, 0.0)))
    out['fam_bias3'] = fb
    pl_ = {}
    for k in range(S.NFAM):
        if share[k] < 0.05:
            continue
        fl = [float(S.face_view(r[k], fc).sum()) for fc in range(5)]
        fc = int(np.argmax(fl))
        cr = S.centroid(r[k], fc); ca = S.centroid(a[k], fc)
        if cr is None or ca is None:
            pl_[S.FAMS[k]] = None; continue
        pl_[S.FAMS[k]] = {'face': fc, 'disp_cm': 100 * math.hypot(ca['u'] - cr['u'], ca['v'] - cr['v']),
                          'spread_ratio': math.hypot(ca['su'], ca['sv']) / max(math.hypot(cr['su'], cr['sv']), 1e-12)}
    out['place'] = pl_
    return out


def halves_noise(Rm):
    """Oracle precision by halves at every scale: sum |R_0 - R_1| / 2 / sum R."""
    Rm = Rm.double().to(DEV)
    r0 = Rm[0, :S.NFAM].sum(0); r1 = Rm[1, :S.NFAM].sum(0); rt = (r0 + r1) / 2
    out = {}
    for s in SCALES:
        f = S.scale_factor(s)
        out[f'noise_{s}'] = float(S.flat_pool(r0 - r1, f).sum(-1).abs().sum()) / 2 / float(S.flat_pool(rt, f).sum())
    return out
