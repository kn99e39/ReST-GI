"""WL113 (Denoise_Reconstructor) Stage C: prior and residual diagnostics with a fixed-operator causal witness (development views
only; rules frozen in protocol/rep113.json stage_C before any Stage C evidence).

  python stageC113.py refs       T_ECRO references (4 x 4096 spp, two halves for the reference variance) of e1, e2, CAR1 and HIST
                                 readouts; deterministic priors and geometry guides of every development view
  python stageC113.py samples    paired noisy frames: spp 1 / 2 / 4 / 8, R replicates each (independent seed family)
  python stageC113.py witness    fixed normalized operators K: direct K(X) vs P + K(X - P) for zero / ECRO / corrupted ECRO / generic /
                                 perfect (diagnostic) priors and the historical bridge; bias^2 / variance decomposition, regions,
                                 residual structure, seams, negative output; Stage C verdict

Component grouping (Stage B semantics): X = X_dir + X_gi with X_dir = e1 (camera event 1, physical LOW) and X_gi = e2 + hl
(camera event 2, physical LOW, + the learned HIGH readout). Native LOW = e1 + e2 and HIGH = hl are kept in the records; the
regrouping is applied identically to every arm. ECRO GI prior P_gi = the CAR1 table read at the camera-event-1 query (outgoing
radiance with >= 2 scattering events toward the camera); ECRO direct prior P_dir = the coarse once-scattered response Bq read there.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core113 as K  # noqa: E402

D = K.OUT / 'stageC'
PROTO = json.loads((HERE / 'protocol' / 'rep113.json').read_text())
RC = PROTO['stage_C']
HIST_PATH = K.REPO / 'results' / 'ecro_material100' / 'sss' / 'model.pt'


def dev_views():
    V = K.views()
    return {t: V[t] for t in RC['dev_tags']}


def view_tables(v):
    A = K.arms()
    car = K.learned_tables(A['CAR1'], v['g'], v['l'], 'car'); K.release()
    hist = K.learned_tables(HIST_PATH, v['g'], v['l'], 'hist'); K.release()
    ctx = K.Ctx113(v['g'], 'C')
    carx = K.corrupt_car(car, np.asarray(ctx.G.PSID), RC['corrupt_seed'])
    return ctx, car, carx, hist


# --------------------------------------------------------------------------------------------------------------------- refs
def refs():
    for i, (tag, v) in enumerate(dev_views().items()):
        p = D / f'ref_{tag}.npz'
        if p.exists():
            continue
        t0 = time.perf_counter()
        ctx, car, carx, hist = view_tables(v)
        light = K.PT.Lights(v['l']); cam = dict(v['cam'], res=K.RES)
        reps = {'CAR1': car['rep'], 'HIST': hist['rep']}
        halves = []
        for h in range(2):
            acc = None
            for j in range(RC['ref_runs_per_half']):
                s = RC['ref_seed0'] + 16 * i + RC['ref_runs_per_half'] * h + j
                f = ctx.frame(light, cam, K.RES, RC['ref_spp_per_run'], s, reps)
                acc = f if acc is None else {k: acc[k] + f[k] for k in f}
            halves.append({k: (x / RC['ref_runs_per_half']).astype(np.float32) for k, x in acc.items()})
        pr = ctx.prior_pass(cam, K.RES, {'P_CAR1': car['rep'], 'P_CAR1x': carx['rep'], 'P_Bq1': K.coarse_rep(car['Bq']),
                                         'P_Bq1x': K.coarse_rep(carx['Bq']), 'P_HIST': hist['rep'], 'P_HISTq': K.coarse_rep(hist['Bq'])},
                            nsub=RC['nsub'])
        gd = ctx.guides(cam, K.RES, nsub=RC['nsub'])
        np.savez_compressed(p, **{f'A_{k}': x for k, x in halves[0].items()}, **{f'B_{k}': x for k, x in halves[1].items()})
        np.savez_compressed(D / f'prior_{tag}.npz', **{k: np.asarray(x, np.float32) for k, x in pr.items()},
                            **{f'g_{k}': x for k, x in gd.items()}, perm=carx['perm'],
                            meta=json.dumps({'tag': tag, 'key': v['key'], 'g': v['g'], 'l': v['l'], 'cam': v['cam']}))
        del ctx; K.release()
        print('REF', tag, round(time.perf_counter() - t0, 1), flush=True)


# ------------------------------------------------------------------------------------------------------------------ samples
def samples():
    for i, (tag, v) in enumerate(dev_views().items()):
        todo = [s for s in RC['spp'] if not (D / f'smp_{tag}_{s}.npz').exists()]
        if not todo:
            continue
        ctx, car, carx, hist = view_tables(v)
        light = K.PT.Lights(v['l']); cam = dict(v['cam'], res=K.RES)
        reps = {'CAR1': car['rep'], 'HIST': hist['rep']}
        for si, spp in enumerate(RC['spp']):
            if spp not in todo:
                continue
            t0 = time.perf_counter()
            st = {k: [] for k in ('e1', 'e2', 'CAR1', 'HIST')}
            for r in range(RC['R']):
                f = ctx.frame(light, cam, K.RES, spp, RC['sample_seed0'] + 1000 * i + 100 * si + r, reps)
                for k in st:
                    st[k].append(f[k].astype(np.float32))
            np.savez_compressed(D / f'smp_{tag}_{spp}.npz', **{k: np.stack(x) for k, x in st.items()})
            print('SMP', tag, spp, round(time.perf_counter() - t0, 1), flush=True)
        del ctx; K.release()


# ------------------------------------------------------------------------------------------------------------------ witness
H5 = (1 / 16, 1 / 4, 3 / 8, 1 / 4, 1 / 16)


class Atrous:
    """Fixed normalized non-negative linear operator: an a-trous cascade of 5 x 5 B-spline taps (steps 1, 2, 4, ...) with
    optional edge stopping from deterministic geometry guides only (shape id, normal, plane distance). Weights are computed
    once per view and never depend on radiance, so the operator is the same for every arm and replicate."""

    def __init__(self, gd, levels, edge, torch, dev):
        self.t = torch; self.levels = levels
        H, W = gd['sid'].shape
        sid = torch.as_tensor(gd['sid'], device=dev)
        n = torch.as_tensor(gd['nrm'], device=dev, dtype=torch.float32).permute(2, 0, 1)
        n = n / n.norm(dim=0, keepdim=True).clamp(min=1e-6)
        pos = torch.as_tensor(gd['pos'], device=dev, dtype=torch.float32).permute(2, 0, 1)
        cov = torch.as_tensor(gd['cov'], device=dev, dtype=torch.float32)
        pos = pos / cov.clamp(min=1e-6)
        self.W = []
        for lv in range(levels):
            st = 2 ** lv; ws = []
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    w = torch.full((H, W), H5[dy + 2] * H5[dx + 2], device=dev)
                    valid = self._shift_valid(H, W, dy * st, dx * st, dev)
                    w = w * valid
                    if edge and (dx or dy):
                        sq = self._shift(sid[None].float(), dy * st, dx * st)[0]
                        nq = self._shift(n, dy * st, dx * st); pq = self._shift(pos, dy * st, dx * st)
                        w = w * (sq == sid.float()).float()
                        w = w * (n * nq).sum(0).clamp(min=0) ** RC['K']['sigma_n']
                        w = w * torch.exp(-((n * (pq - pos)).sum(0).abs() / RC['K']['sigma_plane_m']))
                    ws.append(w)
            Wl = torch.stack(ws)
            self.W.append(Wl / Wl.sum(0, keepdim=True))
        self.offs = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)]

    def _shift(self, x, dy, dx):
        """y[..., i, j] = x[..., i + dy, j + dx] (zero outside)."""
        t = self.t
        out = t.zeros_like(x)
        H, W = x.shape[-2:]
        ys, yd = (slice(dy, H), slice(0, H - dy)) if dy >= 0 else (slice(0, H + dy), slice(-dy, H))
        xs, xd = (slice(dx, W), slice(0, W - dx)) if dx >= 0 else (slice(0, W + dx), slice(-dx, W))
        out[..., yd, xd] = x[..., ys, xs]
        return out

    def _shift_valid(self, H, W, dy, dx, dev):
        return self._shift(self.t.ones((H, W), device=dev), dy, dx)

    def __call__(self, x):
        """x [..., 3, H, W] -> same shape."""
        for lv in range(self.levels):
            st = 2 ** lv
            y = 0
            for k, (dy, dx) in enumerate(self.offs):
                y = y + self.W[lv][k] * self._shift(x, dy * st, dx * st)
            x = y
        return x


def dilate(m, it):
    out = m.copy()
    for _ in range(it):
        o = out.copy()
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            o |= np.roll(np.roll(out, dy, 0), dx, 1)
        out = o
    return out


def masks_of(gd, meta):
    sid, pid, mid, cov, dep = gd['sid'], gd['pid'], gd['mid'], gd['cov'], gd['dep'] / np.maximum(gd['cov'], 1e-6)
    valid = cov > 0.999
    def nb_diff(a):
        out = np.zeros(a.shape, bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                out |= a != np.roll(np.roll(a, dy, 0), dx, 1)
        return out
    jump = np.zeros(dep.shape, bool)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        q = np.roll(np.roll(dep, dy, 0), dx, 1)
        jump |= np.abs(q - dep) > 0.05 * np.maximum(dep, 1e-6)
    sil = valid & (nb_diff(sid) | nb_diff(valid) | jump)
    mat = valid & nb_diff(mid) & ~sil
    sph = valid & (sid == K.T.SID_SPHERE)
    sss_int = sph & ~dilate(sil, 3)
    seam = valid & ~sil & nb_diff(pid)
    g = meta['g']; c = np.asarray(g['S']['c'], np.float64)
    gap = c[2] - K.C.R_SPHERE
    pos = gd['pos'] / np.maximum(gd['cov'], 1e-6)[..., None]
    contact = valid & (np.linalg.norm(pos - np.array([c[0], c[1], 0.0]), axis=-1) < RC['contact_radius_m']) if gap <= RC['contact_gap_max_m'] else np.zeros_like(valid)
    return {'all': valid, 'silhouette': sil, 'material_boundary': mat, 'sss_interior': sss_int, 'contact': contact,
            'patch_seam': seam, 'interior_nonseam': valid & ~sil & ~seam}


def witness():
    import torch
    dev = torch.device('cuda')
    T_ = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=dev)
    chw = lambda a: T_(a).movedim(-1, -3)                                     # [..., H, W, 3] -> [..., 3, H, W]
    out = {}
    for tag in RC['dev_tags']:
        z = np.load(D / f'ref_{tag}.npz'); pz = np.load(D / f'prior_{tag}.npz'); meta = json.loads(str(pz['meta']))
        gd = {k[2:]: pz[k] for k in pz.files if k.startswith('g_')}
        M = masks_of(gd, meta); Mt = {k: torch.as_tensor(m, device=dev) for k, m in M.items()}
        ops = {'K_geo': Atrous(gd, RC['K']['levels'], True, torch, dev), 'K_iso': Atrous(gd, RC['K']['levels'], False, torch, dev)}
        Kw = Atrous(gd, RC['K']['generic_levels'], True, torch, dev)
        half = lambda h, ks: sum(z[f'{h}_{k}'].astype(np.float64) for k in ks)
        grp = {'dir': ('e1',), 'gi': ('e2', 'CAR1'), 'tot': ('e1', 'e2', 'CAR1'), 'h_gi': ('e2', 'HIST'), 'h_tot': ('e1', 'e2', 'HIST')}
        L = {g: chw((half('A', ks) + half('B', ks)) / 2) for g, ks in grp.items()}
        VR = {g: chw(((half('A', ks) - half('B', ks)) / 2) ** 2) for g, ks in grp.items()}
        P = {k: chw(pz[k]) for k in ('P_CAR1', 'P_CAR1x', 'P_Bq1', 'P_Bq1x', 'P_HIST', 'P_HISTq')}
        rec = {'masks_n': {k: int(m.sum()) for k, m in M.items()}, 'spp': {}}

        # ---- noise-free explanatory contract and residual structure (references only)
        def nd_energy(x, pairmask_fn):
            e = []; n_ = 0
            for dy, dx in ((0, 1), (1, 0)):
                q = torch.roll(x, shifts=(-dy, -dx), dims=(-2, -1))
                pm = pairmask_fn(dy, dx)
                e.append((((x - q) ** 2).sum(-3) * pm).sum()); n_ += pm.sum()
            return float(sum(e) / max(float(n_), 1.0))
        sid_t = torch.as_tensor(gd['sid'], device=dev); pid_t = torch.as_tensor(gd['pid'], device=dev); val = Mt['all']
        def pairs(kind):
            def fn(dy, dx):
                sq = torch.roll(sid_t, shifts=(-dy, -dx), dims=(0, 1)); pq = torch.roll(pid_t, shifts=(-dy, -dx), dims=(0, 1))
                vq = torch.roll(val, shifts=(-dy, -dx), dims=(0, 1))
                base = val & vq & (sq == sid_t)
                return (base & (pq != pid_t) if kind == 'seam' else base & (pq == pid_t) if kind == 'inner' else base).float()
            return fn
        ref2_gi = float((L['gi'] ** 2).mean())
        struct = {}
        for name, Pp, Lg in (('zero', 0 * L['gi'], L['gi']), ('ECRO', P['P_CAR1'], L['gi']), ('CORRUPT', P['P_CAR1x'], L['gi']),
                             ('HIST', P['P_HIST'], L['h_gi'])):
            R_ = Lg - Pp
            s = {f'nd_{k}': nd_energy(R_, pairs(k)) / ref2_gi for k in ('all', 'seam', 'inner')}
            s['prior_nd_seam'] = nd_energy(Pp, pairs('seam')) / ref2_gi if name != 'zero' else 0.0
            s['target_nd_seam'] = nd_energy(Lg, pairs('seam')) / ref2_gi
            F_ = torch.fft.rfft2(R_ * val.float()); pw = (F_.abs() ** 2).sum(0)
            fy = torch.fft.fftfreq(R_.shape[-2], device=dev).abs()[:, None]; fx = torch.fft.rfftfreq(R_.shape[-1], device=dev)[None]
            s['hf_fraction'] = float(pw[(fy ** 2 + fx ** 2).sqrt() > 0.25].sum() / pw.sum().clamp(min=1e-30))
            s['energy'] = float(((R_ ** 2).sum(-3) * val).sum() / val.sum()) / ref2_gi
            for on, op in ops.items():                     # deterministic bias term K(R) - R of the fixed-K contract
                s[f'bias2_{on}'] = {mk: float((((op(R_) - R_) ** 2).sum(-3) * Mt[mk]).sum() / Mt[mk].sum().clamp(min=1)) / ref2_gi
                                   for mk in M if M[mk].any()}
            struct[name] = s
        rec['structure'] = struct

        # ---- noisy samples
        for spp in RC['spp']:
            sz = np.load(D / f'smp_{tag}_{spp}.npz')
            X = {'dir': chw(sz['e1']), 'gi': chw(sz['e2'] + sz['CAR1']), 'h_gi': chw(sz['e2'] + sz['HIST'])}   # [R,3,H,W]
            rs = {}
            for on, op in ops.items():
                Kd = op(X['dir']); Kg = op(X['gi']); Kh = op(X['h_gi'])
                G = Kw(X['gi']); Gd = Kw(X['dir'])
                arms = {
                    'RAW': (X['dir'] + X['gi'], 'tot'),
                    'DIRECT': (Kd + Kg, 'tot'),
                    'ECRO': (Kd + P['P_CAR1'] + op(X['gi'] - P['P_CAR1']), 'tot'),
                    'ECRO_Q': (P['P_Bq1'] + op(X['dir'] - P['P_Bq1']) + P['P_CAR1'] + op(X['gi'] - P['P_CAR1']), 'tot'),
                    'CORRUPT': (Kd + P['P_CAR1x'] + op(X['gi'] - P['P_CAR1x']), 'tot'),
                    'GENERIC': (Kd + G + op(X['gi'] - G), 'tot'),
                    'GENERIC_ALL': (Gd + op(X['dir'] - Gd) + G + op(X['gi'] - G), 'tot'),
                    'PERFECT_GI_diag': (Kd + L['gi'] + op(X['gi'] - L['gi']), 'tot'),
                    'H_DIRECT': (Kd + Kh, 'h_tot'),
                    'H_ECRO': (Kd + P['P_HIST'] + op(X['h_gi'] - P['P_HIST']), 'h_tot'),
                    'GI_DIRECT': (Kg, 'gi'), 'GI_ECRO': (P['P_CAR1'] + op(X['gi'] - P['P_CAR1']), 'gi'),
                    'DIR_DIRECT': (Kd, 'dir'), 'DIR_Q': (P['P_Bq1'] + op(X['dir'] - P['P_Bq1']), 'dir'),
                }
                ra = {}
                for an, (Y, g) in arms.items():
                    Lg, vr = L[g], VR[g]
                    mean = Y.mean(0); var = Y.var(0, unbiased=True)
                    neg = (Y < 0).any(-3).float().mean(0)
                    m_ = {}
                    for mk, mt in Mt.items():
                        if not M[mk].any():
                            continue
                        f = mt.float(); nn = f.sum()
                        r2 = float(((Lg ** 2).sum(-3) * f).sum() / nn)
                        if r2 <= 1e-30:              # no reference energy of this group in this region (e.g. unlit): not scored
                            continue
                        mse = float((((Y - Lg) ** 2).sum(-3) * f).sum() / (nn * Y.shape[0]))
                        vref = float((vr.sum(-3) * f).sum() / nn); vv = float((var.sum(-3) * f).sum() / nn)
                        b2 = float((((mean - Lg) ** 2).sum(-3) * f).sum() / nn) - vv / Y.shape[0] - vref
                        lum = lambda a: (a * torch.tensor([0.2126, 0.7152, 0.0722], device=dev)[:, None, None]).sum(-3)
                        m_[mk] = {'rel_mse': (mse - vref) / r2, 'bias2': b2 / r2, 'var': vv / r2, 'ref2': r2,
                                  'signed_bias': float(((lum(mean) - lum(Lg)) * f).sum() / (lum(Lg) * f).sum().clamp(min=1e-30)),
                                  'neg_frac': float((neg * f).sum() / nn),
                                  'neg_mag': float((((-Y).clamp(min=0)).sum(-3) * f).sum() / (Y.shape[0] * ((Lg.sum(-3)) * f).sum().clamp(min=1e-30)))}
                    ra[an] = m_
                rs[on] = ra
            rec['spp'][str(spp)] = rs
            print('WIT', tag, spp, {on: round(rs[on]['ECRO']['all']['rel_mse'] / rs[on]['DIRECT']['all']['rel_mse'], 4) for on in rs}, flush=True)
        out[tag] = rec
        torch.cuda.empty_cache()
    K.jd(out, D / 'witness.json')
    K.jd(decide(out), D / 'verdict_C.json')


def decide(W):
    """Frozen Stage C rule (protocol stage_C.rule), development views, spp = anchor, operator = primary."""
    R = RC['rule']; s = str(R['spp']); op = R['operator']
    rat = lambda a, b, mk='all', q='rel_mse': [W[t]['spp'][s][op][a][mk][q] / W[t]['spp'][s][op][b][mk][q] for t in RC['dev_tags']
                                                 if mk in W[t]['spp'][s][op][a] and mk in W[t]['spp'][s][op][b]
                                                 and W[t]['spp'][s][op][b][mk][q] > 0]
    med = lambda x: float(np.median(x)) if len(x) else None
    c1 = rat('ECRO', 'DIRECT'); c2b = rat('ECRO', 'DIRECT', q='bias2'); c2v = rat('ECRO', 'DIRECT', q='var')
    c3 = rat('ECRO', 'CORRUPT'); c4 = rat('ECRO', 'DIRECT', 'patch_seam')
    q = rat('ECRO_Q', 'ECRO'); g = rat('GENERIC', 'DIRECT'); h = rat('H_ECRO', 'H_DIRECT')
    res = {'operator': op, 'spp': R['spp'],
           'C1_headroom': {'median': med(c1), 'n_below_1': int(sum(x < 1 for x in c1)), 'n': len(c1),
                           'pass': med(c1) is not None and med(c1) <= R['C1_median_max'] and sum(x < 1 for x in c1) >= R['C1_min_views_below_1']},
           'C2_bias': {'median_bias2_ratio': med(c2b), 'var_ratio_range': [float(min(c2v)), float(max(c2v))],
                       'pass': med(c2b) is not None and med(c2b) <= R['C2_bias2_median_max'] and max(abs(x - 1) for x in c2v) <= R['C2_var_tol']},
           'C3_correspondence': {'median_ECRO_over_CORRUPT': med(c3), 'pass': med(c3) is not None and med(c3) <= R['C3_median_max']},
           'C4_seams': {'median_seam_ratio': med(c4), 'pass': med(c4) is not None and med(c4) <= R['C4_median_max']},
           'direct_prior_Bq': {'median_ECRO_Q_over_ECRO': med(q), 'use_in_stage_D': med(q) is not None and med(q) <= R['Q_use_median_max']},
           'generic_descriptive': {'median_GENERIC_over_DIRECT': med(g)},
           'historical_bridge_descriptive': {'median_H_ECRO_over_H_DIRECT': med(h)}}
    ok = [res[k]['pass'] for k in ('C1_headroom', 'C2_bias', 'C3_correspondence', 'C4_seams')]
    res['verdict'] = ('STAGE_C_SUPPORTS_MECHANISM' if all(ok) else
                      'STOP_NO_ACTIONABLE_HEADROOM' if not (ok[0] and ok[1]) else
                      'STOP_NOT_REPRESENTATION_SPECIFIC' if not ok[2] else 'STOP_SEAMS_OVERWHELM')
    return res


if __name__ == '__main__':
    D.mkdir(parents=True, exist_ok=True)
    {'refs': refs, 'samples': samples, 'witness': witness}[sys.argv[1]]()
    sys.stdout.flush(); os._exit(0)
