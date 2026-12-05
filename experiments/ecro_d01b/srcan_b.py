"""WL119B (D01B) Stage C main analysis (GPU, torch + streamed Mitsuba chain samples): source information sufficiency and excursion
attribution for one isolated dielectric object and one output layout.

  python srcan_b.py ROOT OBJ OUTLEV           -> C/srcan_<OBJ>_L<OUTLEV>.json (+ .npz matrices, operators, fine sources, dictionary)

Chain sets (tracer_b.chain_chunks): NSETS independent sets (seeds), each with M samples per output cell (object cell x ECRO bin; table /
EXC semantics), streamed in chunks; nothing per sample is stored. Sets 0 and 1 give the debiased estimates (common random numbers:
predictor and exact field evaluated on the same samples); set 2 runs as two independent halves (slots 2 / 3, M / 2 samples each,
separate seeds) that confirm the S2 selection.
Estimands per light l: F1_exact[o] = E[tau L_l(exit)] (the WL119A F1 estimand), predictors P[o] = E[tau s[in(exit)] / norm[in]] for a
source field s on an input encoding (level, k) and a measure norm (OMEGA frame / W_s), and the WL119A / second EXC matrices applied to s.
Light sets: the 160 Stage C2 lights (WL119A c2_lights for the sphere; the lens set rng 1190603) and a 2048-light dictionary (rng 1190601 /
1190602, ECRO-layout outputs only; lights 0-1535 fit, 1536-2047 held out in the decoder floors).
Frozen rules applied here (protocol stage_C):
  C.1 (sphere): F1_exact vs the WL119A f1 probe replicas: pooled debiased bin <= 0.03, |flux - 1| <= 0.01, SE <= 0.01, and per-light
      q90 <= 0.05 or q90 <= q90_null + 0.02, where q90_null is the expected per-light q90 of the same statistic for pure noise (zero
      bias): independent Gaussian noises per (light, slot) at the variances of the replica differences (chain sets 0 / 1, probe
      replicas), mean over C1_NULL_SIMS simulations (C1_RULE);
  flux ratios weight the output cells by cell area x cos-weighted solid angle (unequal lens cells; equal for the sphere);
  S2 selection: the smallest passing input state; ties by lower error (information encoding: conv_select bin pooled; deployable
      encoding: max(dep1, dep2) bin pooled), then spatial before angular (-level, k); base encodings before conditional ones;
  the dictionary file carries eps16_spread, the s16-recipe precision level of the collision LP (infofloor_b): the mean over the 160 C2
      lights of the S-weighted mean relative |s16_r - s_conv mean| over the realisations r1..r3 (output-level encoding)."""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa: E402
import common_b as CB  # noqa: E402
import lens_b as LB  # noqa: E402
import src_b as SB  # noqa: E402

OBJS = {'sph': C.sphere_cfg('diel', C.FIX_SPHERE_C), 'lens': CB.FIX['LZ']['object'],
        'sph_moved': C.sphere_cfg('diel', C.FIX_SPHERE_C_MOVED), 'lens_moved': CB.FIX['LZ_moved']['object']}
SAMPLES = {('sph', 1): 8192, ('sph', 4): 512, ('lens', 1): 4096, ('sph_moved', 1): 8192, ('lens_moved', 1): 4096}   # moved = same as unmoved (CRN)
NSETS = 3
LADDER = [(1, 1), (2, 1), (4, 1), (1, 2), (2, 2), (4, 2)]          # (object grid level, k): input encodings, m = k^2
LADDER_COND = [(8, 1), (8, 2), (1, 4), (4, 4)]                     # only if no LADDER encoding passes the selection rule
SEL = {'bin_tol': 0.10, 'patch_tol': 0.05, 'flux_tol': 0.05, 'q90_tol': 0.15}
C1_RULE = {'bin_pooled_max': 0.03, 'flux_abs': 0.01, 'se_max': 0.01, 'q90_max': 0.05, 'q90_null_margin': 0.02}
C1_NULL_SIMS = 20
N_DICT_LADDER = 256          # dictionary lights in the resolution ladder (with the 160 C2 lights; fields stored float32)
BATCH_F1 = 16                # lights per F1 accumulation batch of the chain stream (GPU memory headroom; get() reads the same batches)
BATCH_PRED = 16              # lights per predictor accumulation batch (idem; both halved from 32 for GPU memory headroom at the full budget)
ACC_DTYPE = torch.float32    # per-(light, output cell) sums of the chain stream: float32 halves the 4-slot accumulators (lens: ~3.9 -> ~2 GB);
                             # relative rounding <= ~2e-4 worst case over <= 4096 samples per cell, far below the Monte Carlo noise
SEED = {'chains': 1191400000, 'sconv': 1191410000, 's16': 1191420000, 'sdep': 1191430000, 'wmeas': 1191440000}


def jdump(x, fn):
    tmp = Path(str(fn) + '.tmp'); tmp.write_text(json.dumps(x, indent=1)); os.replace(tmp, fn)


def savez(fn, **kw):
    tmp = Path(str(fn) + '.tmp.npz'); np.savez(tmp, **kw); os.replace(tmp, fn)


def lights_of(obj):
    base = 'lens' if obj.startswith('lens') else 'sph'
    if base == 'lens':
        c2 = C.sample_lights(np.random.default_rng(1190603), 160, LB.LENS_C, L=60.0)
        dic = C.sample_lights(np.random.default_rng(1190602), 2048, LB.LENS_C, L=60.0)
    else:
        c2 = C.c2_lights(160)
        dic = C.sample_lights(np.random.default_rng(1190601), 2048, C.FIX_SPHERE_C, L=60.0)
    return c2, dic


def debias(PA, PB, FA, FB, dim=-1):
    """Per-light debiased relative RMS sqrt(max(sum (PA-FA)(PB-FB), 0) / sum FA FB) over `dim` (CRN: A, B independent sets)."""
    num = ((PA - FA) * (PB - FB)).sum(dim); den = (FA * FB).sum(dim)
    return num, den


def summarize(num, den, idx=None):
    """Pooled debiased error (sum num / sum den over lights) with a bootstrap-over-lights 95 % CI and per-light quantiles."""
    num = np.asarray(num, np.float64); den = np.asarray(den, np.float64)
    if idx is not None:
        num, den = num[idx], den[idx]
    per = np.sqrt(np.maximum(num, 0) / np.maximum(den, 1e-300))
    pooled = math.sqrt(max(num.sum(), 0) / max(den.sum(), 1e-300))
    rng = np.random.default_rng(0); bs = []
    for _ in range(400):
        j = rng.integers(0, len(num), len(num))
        bs.append(math.sqrt(max(num[j].sum(), 0) / max(den[j].sum(), 1e-300)))
    return {'pooled': pooled, 'ci95': [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], 'se': float(np.std(bs)),
            'q10': float(np.quantile(per, 0.1)), 'q50': float(np.quantile(per, 0.5)), 'q90': float(np.quantile(per, 0.9)), 'n': int(len(num))}


def main(root, obj, outlev):
    dev = torch.device('cuda')
    import tracer_b as TB
    fn = root / 'C' / f'srcan_{obj}_L{outlev}.json'
    if fn.exists():
        return
    t0 = time.perf_counter()
    G = SB.ObjGeo(OBJS[obj], dev)
    nc_out = G.ncell(outlev); nout = nc_out * C.NB
    M = SAMPLES[(obj, outlev)]
    lc2, ldict = lights_of(obj)
    use_dict = outlev == 1 and obj in ('sph', 'lens')
    L_all = lc2 + (ldict if use_dict else [])
    nL2 = len(lc2); nLa = len(L_all)
    om1 = SB.ObjGeo.om_frame(1, dev)
    R = {'obj': obj, 'outlev': outlev, 'samples_per_cell': M, 'nsets': NSETS, 'n_c2_lights': nL2, 'n_dict': len(ldict) if use_dict else 0}

    # ------------------------------------------------------------------ source fields and measures
    gen = lambda s: torch.Generator(device=dev).manual_seed(int(s))
    enc_list = [(outlev, 1)] + ([e for e in LADDER + LADDER_COND if e != (1, 1)] if outlev == 1 and obj in ('sph', 'lens') else [])
    if obj.startswith('lens'):
        enc_list = [e for e in enc_list if e[0] <= 4]
    # measures: Omega_frame exact; W_s as two independent MC replicas (A used with chain sets 0 / 2a, B with 1 / 2b, so that the debiased
    # metric also removes the measure noise); W_E1 one replica (stored for Stage E)
    meas = {}
    for (lev, k) in enc_list:
        npm = max(32, 131072 // G.ncell(lev))
        wa = G.w_meas(lev, k, npm, 4, gen(SEED['wmeas'] + lev * 10 + k), 's').reshape(-1)
        wb = G.w_meas(lev, k, npm, 4, gen(SEED['wmeas'] + 300 + lev * 10 + k), 's').reshape(-1)
        meas[(lev, k)] = {'om': SB.ObjGeo.om_frame(k, dev).repeat(G.ncell(lev)), 'ws': (wa, wb), 'ws_mean': 0.5 * (wa + wb),
                          'we1': G.w_meas(lev, k, npm, 4, gen(SEED['wmeas'] + 500 + lev * 10 + k), 'e1').reshape(-1)}
    R['W_s_replica_rel_l1'] = {f'{lev},{k}': float(((m['ws'][0] - m['ws'][1]).abs().sum() / (m['ws'][0] + m['ws'][1]).sum()).item()) for (lev, k), m in meas.items()}

    def msr(e, ms, slot):
        return meas[e]['om'] if ms == 'om' else meas[e]['ws'][slot % 2]
    fields = {}            # (name, lev, k) -> [n_lights_field, n_in]
    nptsc = lambda lev: max(16, 65536 // G.ncell(lev))
    # output-level encoding: s16 realisations (r0 = the stored WL119A source for the sphere's C2 lights), s_conv A / B
    lev0 = (outlev, 1)
    if obj == 'sph':
        dset = 'C2_S' if outlev == 1 else 'C2s_S'
        z0 = [np.load(root / 'wl119a' / dset / f'lt_{i:04d}_r0.npz') for i in range(20)]
        s16 = np.concatenate([z['s'] for z in z0])[..., 0]
        nr = s16.shape[1] - nc_out
        fields[('s16r0',) + lev0] = torch.as_tensor(s16[:, nr:], dtype=torch.float64, device=dev).reshape(nL2, -1)
        f1a = np.concatenate([z['f1'] for z in z0])
        z1 = [np.load(root / 'wl119a' / dset / f'lt_{i:04d}_r1.npz') for i in range(20)]
        f1b = np.concatenate([z['f1'] for z in z1])
    for r in (1, 2, 3):
        fields[(f's16r{r}',) + lev0] = G.irradiance(outlev, 1, lc2, 16, 64, gen(SEED['s16'] + r * 100 + outlev)).reshape(nL2, -1)
    for rep in ('A', 'B'):
        fields[(f'sconv{rep}',) + lev0] = G.irradiance(outlev, 1, L_all, nptsc(outlev), 32, gen(SEED['sconv'] + (0 if rep == 'A' else 1) * 1000 + outlev)).reshape(nLa, -1)
    if use_dict:
        fields[('s16r1d',) + lev0] = G.irradiance(1, 1, ldict, 16, 64, gen(SEED['s16'] + 777)).reshape(len(ldict), -1)
    # ladder encodings: s_conv A / B and s_dep r1 / r2 (deployable recipe: 16 points per input cell, 64 m light samples) for the C2 lights and
    # the first N_DICT_LADDER dictionary lights
    Lld = lc2 + (ldict[:N_DICT_LADDER] if use_dict else [])
    for (lev, k) in enc_list:
        if (lev, k) == lev0:
            continue
        for rep in ('A', 'B'):
            fields[(f'sconv{rep}', lev, k)] = G.irradiance(lev, k, Lld, nptsc(lev), 32, gen(SEED['sconv'] + (0 if rep == 'A' else 1) * 1000 + lev * 10 + k)).reshape(len(Lld), -1).float()
        for r in (1, 2):
            fields[(f'sdep{r}', lev, k)] = G.irradiance(lev, k, Lld, 16, 64 * k * k, gen(SEED['sdep'] + r * 100 + lev * 10 + k)).reshape(len(Lld), -1).float()
    if (outlev, 1) == (1, 1) and obj in ('sph', 'lens'):
        for r in (1, 2):
            fields[(f'sdep{r}', 1, 1)] = G.irradiance(1, 1, Lld, 16, 64, gen(SEED['sdep'] + r * 100 + 11)).reshape(len(Lld), -1)
    R['t_fields_s'] = round(time.perf_counter() - t0, 1)

    # predictor specs: (key, field name, (lev, k), measure, light count)
    preds = []
    # output-level encodings of the factorial (s16 realisations, s_conv); the output-level s_dep fields are added once, below, with the
    # ladder's light set (C2 + the first N_DICT_LADDER dictionary lights)
    for nm in [n for (n, l, kk) in fields if (l, kk) == lev0 and n.startswith(('s16r', 'sconv')) and n != 's16r1d']:
        nl_ = nLa if nm.startswith('sconv') else nL2
        for ms in ('om', 'ws'):
            preds.append((f'{nm}|{outlev},1|{ms}', nm, lev0, ms, nl_))
    if use_dict:
        preds.append(('s16r1d|1,1|ws', 's16r1d', lev0, 'ws', len(ldict)))
    for (lev, k) in enc_list:
        if (lev, k) == lev0:
            for nm in ('sdep1', 'sdep2'):
                if (nm, lev, k) in fields:
                    preds.append((f'{nm}|{lev},{k}|ws', nm, (lev, k), 'ws', len(Lld)))
            continue
        for nm in ('sconvA', 'sconvB', 'sdep1', 'sdep2'):
            preds.append((f'{nm}|{lev},{k}|ws', nm, (lev, k), 'ws', len(Lld)))

    # ------------------------------------------------------------------ streamed chain sets
    acc = {}   # (set, key) -> [n_light, nout] sums; key 'F1' / 'F1d' / predictor keys
    cnt = [torch.zeros(nout, dtype=torch.float64, device=dev) for _ in range(NSETS + 1)]   # sets 0, 1, 2a, 2b
    op_keys = {}                                                                          # (lev, k) -> list of (keys, vals) per chunk
    loc = [torch.zeros(nL2, dtype=torch.float64, device=dev), torch.zeros(nL2, dtype=torch.float64, device=dev)]
    flags_hist = np.zeros(16)
    nchunks = 0
    # chain sets 0 and 1 (estimation / selection, M samples per output cell) and the confirmation set 2 as two independent halves
    # (slots 2 and 3, M / 2 samples each, separate seeds)
    for s_ in range(NSETS + 1):
        Ms = M if s_ < 2 else max(1, M // 2)
        for ci, ch in enumerate(TB.chain_chunks(OBJS[obj], outlev, Ms, SEED['chains'] + s_ * 1000 + outlev * 10 + (5 if obj.startswith('lens') else 0),
                                                root=str(root / 'C'))):
            slot = s_
            xe = torch.as_tensor(ch['xe'], device=dev); we = torch.as_tensor(ch['we'], device=dev)
            we = we / torch.clamp(we.norm(dim=1, keepdim=True), min=1e-12)
            tau = torch.as_tensor(ch['tau'], device=dev); cell = torch.as_tensor(ch['cell'], device=dev)
            cnt[slot] += torch.as_tensor(ch['cnt'], device=dev)
            flags_hist += np.bincount(ch['flags'], minlength=16)[:16]
            ins = {e: G.chain_inputs(xe, we, e[0], e[1]) for e in enc_list}

            def add(key, nl, val):         # val [nl, n] -> per output cell sums (ACC_DTYPE; read back in float64 by get())
                a = acc.setdefault((slot, key), torch.zeros(nl, nout, dtype=ACC_DTYPE, device=dev))
                a.index_add_(1, cell, val.to(ACC_DTYPE))
            for i in range(0, nLa, BATCH_F1):
                Lh = SB.light_hit(xe, we, L_all[i:i + BATCH_F1], dev) * tau[None]
                add(f'F1@{i}', Lh.shape[0], Lh)
                if s_ < 2 and i < nL2:
                    inp = G.cell_of(xe, outlev); outp = cell // C.NB
                    j1 = min(nL2, i + BATCH_F1) - i
                    loc[0][i:i + j1] += (Lh[:j1] * (inp != outp)[None]).sum(1); loc[1][i:i + j1] += Lh[:j1].sum(1)
            for (key, nm, e, ms, nl_) in preds:
                fld = fields[(nm,) + e]; idx = ins[e]
                wi = tau / torch.clamp(msr(e, ms, slot)[idx], min=1e-300)      # per-sample measure normalisation (no full-field copy)
                for i in range(0, nl_, BATCH_PRED):
                    add(f'{key}@{i}', min(BATCH_PRED, nl_ - i), fld[i:i + BATCH_PRED][:, idx].double() * wi[None])   # product in float64
            if s_ < 2:
                for e in enc_list:
                    nin = G.ncell(e[0]) * C.NB * e[1] * e[1]
                    key = cell * nin + ins[e]
                    u, inv = torch.unique(key, return_inverse=True)
                    v = torch.zeros(len(u), dtype=torch.float64, device=dev).index_add_(0, inv, tau)
                    op_keys.setdefault(e, []).append((u.cpu().numpy(), v.cpu().numpy()))
            nchunks += 1
            del xe, we, tau, cell, ins
    # float32 sums: a non-finite contribution (overflow of a float64 value) would make its sums non-finite -> fail here, once
    bad = [k for k, v in acc.items() if not bool(torch.isfinite(v).all())]
    if bad:
        raise FloatingPointError(f'non-finite chain-stream sums (float32 accumulation): {bad[:5]}')
    R['flags_hist'] = flags_hist.tolist(); R['n_chunks'] = nchunks
    R['t_stream_s'] = round(time.perf_counter() - t0, 1)

    def get(slot, key, nl):
        parts = []
        for i in range(0, nl, BATCH_F1 if key == 'F1' else BATCH_PRED):
            parts.append(acc[(slot, f'{key}@{i}')])
        return torch.cat(parts)[:nl].double() / torch.clamp(cnt[slot], min=1)[None]
    FA = get(0, 'F1', nLa); FB = get(1, 'F1', nLa); FC = get(2, 'F1', nLa); FD = get(3, 'F1', nLa)
    R['valid_frac'] = float(cnt[0].sum() / (nout * M))
    # flux weights of the output cells: cell area x cos-weighted solid angle of the bin (cell-major, [1, nout])
    omc = (om1.repeat(nc_out) * G.areas(outlev).repeat_interleave(C.NB))[None]

    def met(PA, PB, FA_, FB_, idx=None):
        nb, db = debias(PA, PB, FA_, FB_)
        PAp, PBp, FAp, FBp = [x.view(x.shape[0], -1, C.NB).sum(-1) for x in (PA, PB, FA_, FB_)]
        npch, dp = debias(PAp, PBp, FAp, FBp)
        fl = ((PA + PB) * omc).sum(1) / torch.clamp(((FA_ + FB_) * omc).sum(1), min=1e-300)
        out = {'bin': summarize(nb.cpu().numpy(), db.cpu().numpy(), idx), 'patch': summarize(npch.cpu().numpy(), dp.cpu().numpy(), idx)}
        f = fl.cpu().numpy() if idx is None else fl.cpu().numpy()[idx]
        out['flux'] = {'pooled': float(np.median(f)), 'q10': float(np.quantile(f, 0.1)), 'q90': float(np.quantile(f, 0.9))}
        return out
    tr = list(range(128)); ho = list(range(128, 160))

    # ------------------------------------------------------------------ C.1 qualification against the WL119A F1 probes (sphere)
    if obj == 'sph':
        fa = torch.as_tensor(f1a[..., 0], dtype=torch.float64, device=dev).reshape(nL2, -1)
        fb = torch.as_tensor(f1b[..., 0], dtype=torch.float64, device=dev).reshape(nL2, -1)
        q = met(FA[:nL2], FB[:nL2], fa, fb)
        # per-light q90 null (zero bias by construction): the per-light statistic sqrt(max(sum (eA - ea)(eB - eb), 0) / sum fa fb) of
        # pure noise, with independent Gaussian noises per (light, slot) at the variances estimated from the replica differences
        # (chain sets 0 / 1: (FA - FB)^2 / 2; probe replicas: (fa - fb)^2 / 2); q90_null = mean over C1_NULL_SIMS simulations
        g90 = torch.Generator(device=dev).manual_seed(1191450001)
        sF = torch.sqrt(0.5 * (FA[:nL2] - FB[:nL2]) ** 2); sf = torch.sqrt(0.5 * (fa - fb) ** 2)
        den_l = (fa * fb).sum(1)
        q90s = []
        for _ in range(C1_NULL_SIMS):
            z = [torch.randn(sF.shape, generator=g90, device=dev, dtype=torch.float64) for _ in range(4)]
            num_l = ((sF * z[0] - sf * z[1]) * (sF * z[2] - sf * z[3])).sum(1)
            per = torch.sqrt(torch.clamp(num_l, min=0) / torch.clamp(den_l, min=1e-300))
            q90s.append(float(torch.quantile(per, 0.9)))
        q90_null = float(np.mean(q90s))
        cr = C1_RULE
        q90_ok = bool(q['bin']['q90'] <= cr['q90_max'] or q['bin']['q90'] <= q90_null + cr['q90_null_margin'])
        R['C1_qualification'] = q
        R['C1_rule'] = cr
        R['C1_q90_null'] = {'q90': q['bin']['q90'], 'q90_null': q90_null, 'q90_null_sims': q90s, 'q90_ok': q90_ok,
                            'null': 'zero-bias Gaussian noise per (light, slot) at the replica-difference variances (chain sets 0 / 1, probe replicas)',
                            'rule': 'per-light q90 criterion passes iff q90 <= q90_max or q90 <= q90_null + q90_null_margin'}
        R['C1_qualified'] = bool(q['bin']['pooled'] <= cr['bin_pooled_max'] and abs(q['flux']['pooled'] - 1) <= cr['flux_abs']
                                 and q['bin']['se'] <= cr['se_max'] and q90_ok)
        R['probe_replica_noise_rel_l1'] = float(((fa - fb).abs().sum(1) / (fa + fb).sum(1)).median())
    # oracle first-event input for Stage E (converged F1_exact: sample-weighted mean of the four set estimates; sets 2a / 2b carry M / 2)
    F1m = ((2 * FA + 2 * FB + FC + FD) / 6.0)[:nL2]
    savez(root / 'C' / f'f1exact_{obj}_L{outlev}.npz', F1=F1m.cpu().numpy().astype(np.float32).reshape(nL2, nc_out, C.NB),
          F1A=FA[:nL2].cpu().numpy().astype(np.float32).reshape(nL2, nc_out, C.NB), F1B=FB[:nL2].cpu().numpy().astype(np.float32).reshape(nL2, nc_out, C.NB))

    # ------------------------------------------------------------------ C.2 factorial (output-level encoding)
    fac = {}
    exc_mats = {}
    if outlev == 1 and obj == 'sph':
        exc_mats['exc1'] = torch.as_tensor(np.load(root / 'wl119a' / 'C' / 'exc.npz')['T'], dtype=torch.float64, device=dev)
        e2 = root / 'C' / 'exc2.npz'
        if e2.exists():
            exc_mats['exc2'] = torch.as_tensor(np.load(e2)['T'], dtype=torch.float64, device=dev)
    sfields = [n for (n, l, kk) in fields if (l, kk) == lev0 and n.startswith(('s16r', 'sconv')) and n != 's16r1d']
    for nm in sfields:
        nl_ = nL2
        fld = fields[(nm,) + lev0][:nl_]
        for ms in ('om', 'ws'):
            PA = get(0, f'{nm}|{outlev},1|{ms}', nl_ if not nm.startswith('sconv') else nLa)[:nl_]
            PB = get(1, f'{nm}|{outlev},1|{ms}', nl_ if not nm.startswith('sconv') else nLa)[:nl_]
            fac[f'chain|{nm}|{ms}'] = (PA, PB)
            for en, T in exc_mats.items():
                PA_ = (T @ (fld.double() / msr(lev0, ms, 0)[None]).T).T
                PB_ = PA_ if ms == 'om' else (T @ (fld.double() / msr(lev0, ms, 1)[None]).T).T
                fac[f'{en}|{nm}|{ms}'] = (PA_, PB_)
    R['C2_factorial'] = {k: {'all': met(PA, PB, FA[:nL2], FB[:nL2]), 'heldout': met(PA, PB, FA[:nL2], FB[:nL2], ho)} for k, (PA, PB) in fac.items()}
    # paired step norms (CRN where both are chain predictors): measure, source estimation, realisation
    steps = {}

    def stepnorm(k1, k2):
        A1, B1 = fac[k1]; A2, B2 = fac[k2]
        num = ((A1 - A2) * (B1 - B2)).sum(1); den = (FA[:nL2] * FB[:nL2]).sum(1)
        tot_num = ((A1 - FA[:nL2]) * (B1 - FB[:nL2])).sum(1)
        inner = ((A1 - A2) * (B1 - FB[:nL2])).sum(1)          # signed <Delta, E_total> (debiased by set pairing)
        return {'norm': summarize(num.cpu().numpy(), den.cpu().numpy()), 'inner_over_total': float(inner.sum() / max(float(tot_num.sum()), 1e-300))}
    if obj == 'sph' and outlev == 1:
        for nm in sfields:
            steps[f'measure|chain|{nm}'] = stepnorm(f'chain|{nm}|om', f'chain|{nm}|ws')
        for ms in ('om', 'ws'):
            steps[f'source_estimation|chain|s16r0-sconvA|{ms}'] = stepnorm(f'chain|s16r0|{ms}', f'chain|sconvA|{ms}')
            for en in exc_mats:
                steps[f'realisation|{en}-chain|s16r0|{ms}'] = stepnorm(f'{en}|s16r0|{ms}', f'chain|s16r0|{ms}')
            if 'exc2' in exc_mats:
                steps[f'realisation|exc1-exc2|s16r0|{ms}'] = stepnorm(f'exc1|s16r0|{ms}', f'exc2|s16r0|{ms}')
    R['C2_steps'] = steps
    R['s16_realisation_spread_rel_l1'] = float(np.median([((fields[(f's16r{a}',) + lev0] - fields[(f's16r{b}',) + lev0]).abs().sum(1) /
                                                            fields[(f's16r{b}',) + lev0].sum(1)).median().item() for a, b in ((1, 2), (1, 3), (2, 3))]))
    R['sconv_replica_rel_l1'] = float(((fields[('sconvA',) + lev0][:nL2] - fields[('sconvB',) + lev0][:nL2]).abs().sum(1) /
                                       fields[('sconvB',) + lev0][:nL2].sum(1)).median().item())

    # ------------------------------------------------------------------ C.5 resolution ladder and the frozen S2 selection
    ladder = {}
    if outlev == 1 and obj in ('sph', 'lens'):
        nld = len(Lld)
        sel_idx = list(range(128)) + list(range(nL2, nld))      # training C2 lights + dictionary ladder lights (no held-out light)
        for (lev, k) in enc_list:
            nm_c = ('sconvA', 'sconvB'); nmd = ('sdep1', 'sdep2')
            if (lev, k) == lev0:
                cA = get(0, 'sconvA|1,1|ws', nLa); cB = get(1, 'sconvB|1,1|ws', nLa)
                cA = torch.cat([cA[:nL2], cA[nL2:nL2 + (nld - nL2)]]); cB = torch.cat([cB[:nL2], cB[nL2:nL2 + (nld - nL2)]])
            else:
                cA = get(0, f'sconvA|{lev},{k}|ws', nld); cB = get(1, f'sconvB|{lev},{k}|ws', nld)
            dA = get(0, f'sdep1|{lev},{k}|ws', nld); dB = get(1, f'sdep1|{lev},{k}|ws', nld)
            d2A = get(0, f'sdep2|{lev},{k}|ws', nld); d2B = get(1, f'sdep2|{lev},{k}|ws', nld)
            Fs = torch.cat([FA[:nL2], FA[nL2:nL2 + (nld - nL2)]]) if nld > nL2 else FA[:nL2]
            Ft = torch.cat([FB[:nL2], FB[nL2:nL2 + (nld - nL2)]]) if nld > nL2 else FB[:nL2]
            # confirmation on the independent halves of set 2
            cC = get(2, f'sconvA|{lev},{k}|ws' if (lev, k) != lev0 else 'sconvA|1,1|ws', nld if (lev, k) != lev0 else nLa)[:nld]
            cD = get(3, f'sconvA|{lev},{k}|ws' if (lev, k) != lev0 else 'sconvA|1,1|ws', nld if (lev, k) != lev0 else nLa)[:nld]
            dC = get(2, f'sdep1|{lev},{k}|ws', nld); dD = get(3, f'sdep1|{lev},{k}|ws', nld)
            Fc = torch.cat([FC[:nL2], FC[nL2:nld]]); Fd = torch.cat([FD[:nL2], FD[nL2:nld]])
            nm_ = f'{SB.LEVEL_NAMES[lev]}_m{k * k}'
            ladder[nm_] = {'level': lev, 'k': k, 'm': k * k, 'n_in': int(G.ncell(lev) * C.NB * k * k),
                           'conv_select': met(cA, cB, Fs, Ft, sel_idx), 'dep1_select': met(dA, dB, Fs, Ft, sel_idx),
                           'dep2_select': met(d2A, d2B, Fs, Ft, sel_idx), 'conv_heldout': met(cA, cB, Fs, Ft, ho), 'dep1_heldout': met(dA, dB, Fs, Ft, ho),
                           'conv_confirm_set2': met(cC, cD, Fc, Fd, sel_idx), 'dep1_confirm_set2': met(dC, dD, Fc, Fd, sel_idx),
                           'conditional': (lev, k) in LADDER_COND}

        def passes(m_):
            return (m_['bin']['pooled'] <= SEL['bin_tol'] and m_['bin']['ci95'][1] <= SEL['bin_tol'] + m_['bin']['se'] and m_['patch']['pooled'] <= SEL['patch_tol']
                    and abs(m_['flux']['pooled'] - 1) <= SEL['flux_tol'] and m_['bin']['q90'] <= SEL['q90_tol'])
        order = sorted(ladder.values(), key=lambda e: (e['n_in'], -e['level'], e['k']))
        base = [e for e in order if not e['conditional']]
        cond = [e for e in order if e['conditional']]

        def pick(cands, ok, err):
            """Among the passing encodings of the smallest passing input state: lower error first, then spatial before angular."""
            pas = [e for e in cands if ok(e)]
            if not pas:
                return None
            n0 = min(e['n_in'] for e in pas)
            return min((e for e in pas if e['n_in'] == n0), key=lambda e: (err(e), -e['level'], e['k']))
        ok_info = lambda e: passes(e['conv_select'])
        ok_dep = lambda e: passes(e['dep1_select']) and passes(e['dep2_select'])
        err_info = lambda e: e['conv_select']['bin']['pooled']
        err_dep = lambda e: max(e['dep1_select']['bin']['pooled'], e['dep2_select']['bin']['pooled'])
        info_sel = pick(base, ok_info, err_info) or pick(cond, ok_info, err_info)          # base encodings before conditional ones
        dep_sel = pick(base, ok_dep, err_dep) or pick(cond, ok_dep, err_dep)
        best = min(order, key=lambda e: e['dep1_select']['bin']['pooled'])
        chosen = dep_sel or best
        R['S2_selection'] = {'information_sufficient_encoding': (f"{SB.LEVEL_NAMES[info_sel['level']]}_m{info_sel['m']}" if info_sel else None),
                             'deployable_sufficient_encoding': (f"{SB.LEVEL_NAMES[dep_sel['level']]}_m{dep_sel['m']}" if dep_sel else None),
                             'level_name': SB.LEVEL_NAMES[chosen['level']], 'level': chosen['level'], 'k': chosen['k'], 'm': chosen['m'],
                             'deployable_resolution_sufficient': dep_sel is not None,
                             'confirmed_on_set2': bool(passes(chosen['dep1_confirm_set2'])) if dep_sel else None, 'rule': SEL,
                             'tie_break': 'smallest passing input state; then lower error (information: conv_select bin pooled; deployable: '
                                          'max(dep1, dep2) bin pooled); then spatial before angular (-level, k); base before conditional'}
    R['C5_ladder'] = ladder
    # chain-set operators X (sets 0 + 1) at every evaluated encoding (Stage E, translation-invariance check) and the fine deployable
    # sources of the 160 C2 lights (Stage E2e)
    for (lev, k) in enc_list:
        nin = G.ncell(lev) * C.NB * k * k
        kk = np.concatenate([a for a, _ in op_keys[(lev, k)]]); vv = np.concatenate([b for _, b in op_keys[(lev, k)]])
        uk, inv = np.unique(kk, return_inverse=True); vs = np.bincount(inv, weights=vv)
        c01 = (cnt[0] + cnt[1]).cpu().numpy()
        rr = (uk // nin).astype(np.int32); cc = (uk % nin).astype(np.int32); vs = vs / np.maximum(c01[rr], 1)
        savez(root / 'C' / f'op_{obj}_{SB.LEVEL_NAMES[outlev]}_in_{SB.LEVEL_NAMES[lev]}_m{k * k}.npz', rows=rr, cols=cc, vals=vs.astype(np.float32),
              shape=np.array([nout, nin]), w_s=meas[(lev, k)]['ws_mean'].cpu().numpy().astype(np.float32),
              w_e1=meas[(lev, k)]['we1'].cpu().numpy().astype(np.float32), om_frame=meas[(lev, k)]['om'].cpu().numpy().astype(np.float32))
        ladder.get(f'{SB.LEVEL_NAMES[lev]}_m{k * k}', {})['op_nnz'] = int(len(vs))
        if ('sdep1', lev, k) in fields:
            savez(root / 'C' / f'srcfine_{obj}_{SB.LEVEL_NAMES[outlev]}_{SB.LEVEL_NAMES[lev]}_m{k * k}.npz',
                  s=fields[('sdep1', lev, k)][:nL2].cpu().numpy().astype(np.float32)[..., None].repeat(3, -1))
    # ------------------------------------------------------------------ C.6 locality
    R['C6_nonlocal_exit_share'] = summarize((loc[0] / torch.clamp(loc[1], min=1e-300)).cpu().numpy() ** 2, np.ones(nL2))
    R['C6_nonlocal_exit_share_median'] = float(torch.median(loc[0] / torch.clamp(loc[1], min=1e-300)).item())
    # ------------------------------------------------------------------ dictionary matrices for the decoder floors and the collision LP
    if use_dict:
        sd = slice(nL2, nLa)
        # s16-recipe precision level of the collision LP: per C2 light, the S-weighted mean relative |s16_r - s_conv mean| (S = s_conv
        # mean; the infofloor_b weighting), averaged over the realisations r1..r3 and the 160 C2 lights (output-level encoding)
        Sc2 = 0.5 * (fields[('sconvA',) + lev0][:nL2] + fields[('sconvB',) + lev0][:nL2])
        wts16 = Sc2 / torch.clamp(Sc2.sum(1, keepdim=True), min=1e-30)
        sp16 = torch.stack([((fields[(f's16r{r}',) + lev0] - Sc2).abs() / torch.clamp(Sc2, min=1e-30) * wts16).sum(1) for r in (1, 2, 3)])
        eps16_spread = float(sp16.mean().item())
        R['eps16_spread'] = eps16_spread
        R['eps16_spread_per_realisation'] = [float(x) for x in sp16.mean(1).cpu().numpy()]
        savez(root / 'C' / f'dict_{obj}.npz', eps16_spread=np.float64(eps16_spread), sA=fields[('sconvA',) + lev0][sd].cpu().numpy().astype(np.float32),
              sB=fields[('sconvB',) + lev0][sd].cpu().numpy().astype(np.float32), s16=fields[('s16r1d',) + lev0].cpu().numpy().astype(np.float32),
              FA=FA[sd].cpu().numpy().astype(np.float32), FB=FB[sd].cpu().numpy().astype(np.float32),
              FC=FC[sd].cpu().numpy().astype(np.float32), FD=FD[sd].cpu().numpy().astype(np.float32),
              pos=np.array([l['pos'] for l in ldict], np.float32), om=om1.cpu().numpy().astype(np.float32),
              c2_sA=fields[('sconvA',) + lev0][:nL2].cpu().numpy().astype(np.float32), c2_sB=fields[('sconvB',) + lev0][:nL2].cpu().numpy().astype(np.float32),
              c2_FA=FA[:nL2].cpu().numpy().astype(np.float32), c2_FB=FB[:nL2].cpu().numpy().astype(np.float32))
    R['t_total_s'] = round(time.perf_counter() - t0, 1)
    R['gpu_mem_peak_mib'] = torch.cuda.max_memory_allocated() / 2 ** 20
    jdump(R, fn)
    print(json.dumps({'obj': obj, 'outlev': outlev, 't': R['t_total_s'], 'qualified': R.get('C1_qualified')}), flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 4 and int(sys.argv[4]) > 1:          # development scale: divides the chain samples
        sc_ = int(sys.argv[4])
        SAMPLES = {k: max(16, v // sc_) for k, v in SAMPLES.items()}
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
    sys.stdout.flush()
    os._exit(0)
