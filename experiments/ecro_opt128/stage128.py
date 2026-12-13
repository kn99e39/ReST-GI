"""WL128 primary stage driver (reads protocol/protocol128.json; every primary number is produced here).

  python stage128.py A            analytic tests, oracle vs Mitsuba light tracer, path-family support, gate G_A
  python stage128.py BC FIXTURE   physical arms (Stage B, gate G_B), then training + learned arms (Stage C, gate G_C) for one fixture
  python stage128.py D FIXTURE    Mitsuba Q / native N references and optical readouts (Stage D)
  python stage128.py E EDIT       frozen-weight rigid edit (Stage E)
"""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch

import common128 as CM
import optics128 as O
import ports128 as P
import scene128 as S
import oracle128 as OR
import arms128 as A
import learn128 as L
import evalbc128 as E

DT, DEV = O.DT, O.DEV


def light_fix():
    return S.sample_lights(1280001, 4, S.LIGHT_AVOID)[0] if CM.DEV_MODE else S.FIX_LIGHT


def configs(pr, pl, name):
    if CM.DEV_MODE:                       # development lights only (seed 1280001); no primary source configuration
        dl = S.sample_lights(1280001, 4, S.LIGHT_AVOID)
        cf = [('FIX', 'light', dl[0])] + [(f'H{i}', 'light', dl[i]) for i in (1, 2, 3)]
    else:
        cf = [('FIX', 'light', S.FIX_LIGHT)]
        for i, lt in enumerate(S.held_lights()):
            cf.append((f'H{i + 1}', 'light', lt))
    beams, info = S.beam_pair(pl, **{k: v for k, v in pr['beams'].items() if k != 'rule'})
    cf += [('BEAM_A', 'beam', beams[0]), ('BEAM_B', 'beam', beams[1])]
    return cf, info


# ================================================================================================ Stage A
def stage_a(pr):
    out = CM.OUT / 'stageA'; log = CM.Log(out / 'log.txt')
    pa = pr['stageA']
    rep = {'env': CM.env()}
    import tests128 as T
    T.RES.clear()
    for t in (T.t_fresnel, T.t_slab, T.t_sphere, T.t_prism, T.t_closure, T.t_reciprocity, T.t_ggx, T.t_ports, T.t_lattice, T.t_rigid,
              T.t_null_optics):
        t()
    rep['tests'] = {'n': len(T.RES), 'n_pass': sum(r['pass'] for r in T.RES), 'tests': T.RES}
    log('tests', rep['tests']['n_pass'], '/', rep['tests']['n'])
    import mitsuba_check128 as MC
    rep['fixtures'] = {}
    for fi, name in enumerate(pr['fixtures']):
        pl = S.placement(name)
        a = OR.run(pl, light_fix(), pa['n_oracle'], seed=pa['seed_oracle'] + fi)
        b = MC.run(pl, light_fix(), pa['n_mitsuba'], seed=pa['seed_mitsuba'] + fi)
        Ma = a['maps'][:, :S.NFAM].float().cpu(); Mb = torch.zeros_like(a['maps']).float().cpu(); Mb[:, :S.NFAM] = b['maps'].float().cpu()
        Ma5 = a['maps'].float().cpu(); Ma5[:, S.NFAM] = 0
        m = E.metrics(Mb, Ma5)
        kf = a['kflux'].sum(1).cpu().numpy(); kf = kf / kf.sum()
        r = {'oracle': {k: a[k] for k in ('seconds', 'n_atoms', 'seed', 'closure', 'ledger')}, 'mitsuba': {k: b[k] for k in ('seconds', 'n_photons', 'seed')},
             'metrics_mitsuba_vs_oracle': m, 'oracle_noise': E.halves_noise(Ma5), 'branch_share': kf.tolist(),
             'beyond_KB_share': float(kf[1 + A.KB:].sum()), 'trapped_share': float(np.sum(a['ledger']['trapped']) / np.sum(a['ledger']['incident']))}
        famrel = [x for x, s in zip(m['fam_rel'], m['fam_share']) if x is not None and s >= 0.05]
        g = pa['gate']
        r['gate'] = {'flux': abs(m['flux_rel']) <= g['flux_rel'], 'family': all(abs(x) <= g['fam_rel'] for x in famrel),
                     'bias3': m['bias_3.125'] <= g['bias_3.125'], 'bias25': m['bias_25.0'] <= g['bias_25.0'], 'closure': a['closure'] <= 1e-9}
        r['gate']['pass'] = all(r['gate'].values())
        rep['fixtures'][name] = r
        log(name, 'flux', round(m['flux_rel'], 5), 'fam', m['fam_rel'], 'bias3', round(m['bias_3.125'], 4), 'bias25', round(m['bias_25.0'], 4),
            'gate', r['gate']['pass'], 'beyondKB', round(r['beyond_KB_share'], 5))
        torch.save({'B0': a['maps'].float().cpu(), 'MI': b['maps'].float().cpu()}, out / f'maps_{name}.pt')
        CM.throttle()
    rep['G_A'] = {'tests': rep['tests']['n_pass'] == rep['tests']['n'], 'fixtures': {k: v['gate']['pass'] for k, v in rep['fixtures'].items()}}
    rep['G_A']['pass'] = rep['G_A']['tests'] and all(rep['G_A']['fixtures'].values())
    rep['peak_gpu_bytes_stage'] = torch.cuda.max_memory_allocated()
    CM.jd(rep, out / 'stageA.json')
    log('G_A', rep['G_A'])
    return rep['G_A']['pass']


# ================================================================================================ Stage B / C
PHYS = ['B0', 'C0', 'B0a', 'B0af', 'B2', 'B2f', 'B3', 'B3f', 'C1', 'C4', 'C4a']
PHYS_SMOOTH = ['B4', 'B4f']


def learned_contract(pl, net, gen):
    """Learned source contract on fixed exact atoms: homogeneity (2x flux), superposition (two disjoint atom sets), zero input,
    non-negative throughput, output finite."""
    Pb, f, d_in, flux = S.atoms(pl, light_fix(), 200000, gen)
    lr = L.Learned(pl, net, 'all')

    def run(fl, sl=slice(None)):
        maps = torch.zeros((S.NFAM + 1, S.NBIN, 3), dtype=DT, device=DEV)
        g = torch.Generator(device=DEV); g.manual_seed(5)
        lr.eval(A.Sink(pl, light_fix(), maps), Pb[sl], f[sl], d_in[sl], fl[sl], g)
        return maps
    base = run(flux)
    h = run(2 * flux)
    n2 = Pb.shape[0] // 2
    s1 = run(flux, slice(0, n2)); s2 = run(flux, slice(n2, None))
    z = run(torch.zeros_like(flux))
    with torch.no_grad():
        out = net(L.features(pl.dom, Pb, f, d_in))
    tot = float(base.sum())
    return {'homogeneity': float((h - 2 * base).abs().sum()) / (2 * tot), 'superposition': float((s1 + s2 - base).abs().sum()) / tot,
            'zero': float(z.abs().sum()), 'tau_min': float(out['tau'].min()), 'finite': bool(torch.isfinite(out['p']).all() and torch.isfinite(out['w']).all()),
            'rough_note': 'rough fixtures draw a seeded Gaussian footprint; the superposition check uses separate draws' if pl.dom.alpha > 0 else None}


def stage_bc(pr, name):
    out = CM.OUT / 'stageBC' / name; log = CM.Log(out / 'log.txt')
    pb, pc = pr['stageB'], pr['stageC']
    pl = S.placement(name)
    smooth = pl.dom.alpha == 0
    cf, binfo = configs(pr, pl, name)
    rep = {'env': CM.env(), 'fixture': name, 'placement': pl.ident(), 'beam_info': binfo, 'configs': {c[0]: c[2] for c in cf}}
    log('fixture', name, 'beam cells', binfo)
    g = torch.Generator(device=DEV); g.manual_seed(pb['table_seed'])
    t0 = time.time(); tabs = {'C1': A.ScalarTable(pl, pb['c1_per_cell'], g)}
    torch.save(tabs['C1'].T.cpu(), out / 'C1_table.pt')
    rep['tables'] = {'C1': {'seconds': tabs['C1'].seconds, 'bytes': tabs['C1'].bytes, 'sha256': CM.sha_file(out / 'C1_table.pt')}}
    arms = list(PHYS)
    if smooth:
        for k, lat in (('B4', A.SRC), ('B4f', A.SRCF)):
            tb = A.CorrTable(pl, P.Lattice(*lat))
            rep['tables'][k] = {'seconds': tb.seconds, 'bytes': tb.bytes}
            tabs[k] = tb
        arms += PHYS_SMOOTH
    log('tables', rep['tables'])
    # ---------------------------------------------------------------- Stage B
    rep['B'] = {}
    fixmaps = {}
    for ci, (cname, src, obj) in enumerate(cf):
        t0 = time.time()
        res, info = run_arms(pl, src, obj, pb['n_half'], pb['seed'] + 100 * ci, arms, {}, tabs)
        rep['B'][cname] = {'noise': E.halves_noise(res['B0']), 'info': info,
                           'metrics': {a: E.metrics(res[a], res['B0']) for a in arms if a != 'B0'}}
        rep['B'][cname]['metrics']['B0'] = E.metrics(res['B0'], res['B0'])
        if cname == 'FIX':
            fixmaps.update({a: res[a].mean(0) for a in arms})
        if cname.startswith('BEAM'):
            fixmaps.update({f'{cname}:{a}': res[a].mean(0) for a in arms})
        log('B', cname, f'{time.time() - t0:.0f}s', {a: round(rep['B'][cname]['metrics'][a]['bias_3.125'], 3) for a in arms})
        CM.throttle()
    rep['G_B'] = gate_b(pr, rep, smooth)
    log('G_B', rep['G_B'])
    torch.save(fixmaps, out / 'maps_B.pt')
    rep['peak_gpu_bytes_stage'] = torch.cuda.max_memory_allocated()
    CM.jd(rep, out / 'stageBC.json')
    if not rep['G_B']['pass']:
        log('G_B failed: Stage C not run for', name)
        return False
    for k in ('B4', 'B4f'):                       # correspondence tables are Stage B arms only; free their GPU memory
        tabs.pop(k, None)
    torch.cuda.empty_cache()
    # ---------------------------------------------------------------- Stage C: training (2 seeds)
    nets, rep['C_train'] = {}, {}
    for s in pc['seeds']:
        t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        n_tr = pc['n_train'] if smooth else pc['n_train_rough']
        net, tr = L.train(pl, s, n_tr, pc['n_val'], pc['steps'], batch=pc['batch'], lr=pc['lr'], log=log,
                          refresh_every=pc['refresh_every'], refresh_frac=pc['refresh_frac'], M=pc['rough_moment_samples'])
        ck = out / f'C3_seed{s}.pt'
        torch.save(net.state_dict(), ck)
        tr['checkpoint'] = str(ck.relative_to(CM.REPO)); tr['checkpoint_sha256'] = CM.sha_file(ck)
        gg = torch.Generator(device=DEV); gg.manual_seed(77)
        tr['peak_gpu_bytes_training'] = torch.cuda.max_memory_allocated()
        tr['contract'] = learned_contract(pl, net, gg)
        rep['C_train'][s] = tr
        nets[s] = net
        log('trained seed', s, f'{time.time() - t0:.0f}s', 'hash', tr['param_hash'][:16], 'contract', tr['contract'])
        CM.throttle()
    # ---------------------------------------------------------------- Stage C: learned arms
    larms, lnets = ['B0', 'C0', 'B0a', 'B0af'], {}
    for s in pc['seeds']:
        for pre, mode in (('C3', 'all'), ('C3h', 'hyb'), ('C3a', 'all'), ('C2a', 'all'), ('C3af', 'all'), ('C2af', 'all')):
            a = f'{pre}_s{s}'
            larms.append(a); lnets[a] = L.Learned(pl, nets[s], mode)
    rep['C'] = {}
    for ci, (cname, src, obj) in enumerate(cf):
        t0 = time.time()
        res, info = run_arms(pl, src, obj, pb['n_half'], pb['seed'] + 100 * ci, larms, lnets, tabs)
        rep['C'][cname] = {'info': info, 'metrics': {a: E.metrics(res[a], res['B0']) for a in larms if a != 'B0'}}
        # learned approximation excess over the physical capacity of the same input contract
        rep['C'][cname]['vs_capacity'] = {a: E.metrics(res[a], res[ref]) for a in larms for pre, ref in (('C3_', 'C0'), ('C3a_', 'B0a'), ('C3af_', 'B0af'))
                                          if a.startswith(pre)}
        if cname == 'FIX':
            rep['C'][cname]['b0_repro_rel_l1'] = float((res['B0'].mean(0) - fixmaps['B0']).abs().sum() / fixmaps['B0'][:S.NFAM].abs().sum())
        if cname == 'FIX':
            fixmaps.update({a: res[a].mean(0) for a in larms if a != 'B0'})
        if cname.startswith('BEAM'):
            fixmaps.update({f'{cname}:{a}': res[a].mean(0) for a in larms if a.startswith(('C3_', 'C3a_', 'C3af_'))})
        log('C', cname, f'{time.time() - t0:.0f}s', {a: round(rep['C'][cname]['metrics'][a]['bias_3.125'], 3) for a in larms if a != 'B0'})
        CM.throttle()
    rep['scalar_ambiguity'] = beam_separation(fixmaps)
    log('beam separation', rep['scalar_ambiguity'])
    rep['G_C'] = gate_c(pr, rep, smooth)
    log('G_C', rep['G_C'])
    torch.save(fixmaps, out / 'maps_BC.pt')
    rep['peak_gpu_bytes_stage'] = torch.cuda.max_memory_allocated()
    CM.jd(rep, out / 'stageBC.json')
    return rep['G_C']['pass']


def beam_separation(fixmaps):
    """Scalar-ambiguity witness: BEAM_A / BEAM_B enter the same exterior port cell with the same object-local direction at different
    positions. Per arm X at 3.125 cm: sep = sum |X_A - X_B| / sum |B0_A - B0_B| (1 = the oracle's separation; a cell-scalar state
    gives ~ its sampling noise) and err = sum |(X_A - X_B) - (B0_A - B0_B)| / sum |B0_A - B0_B|."""
    f3 = S.scale_factor(3.125)
    pool = lambda m: S.flat_pool(m[:S.NFAM].sum(0).double().to(DEV), f3).sum(-1)
    ref = pool(fixmaps['BEAM_A:B0']) - pool(fixmaps['BEAM_B:B0'])
    den = float(ref.abs().sum())
    out = {'oracle_sep_flux_fraction': den / float(pool(fixmaps['BEAM_A:B0']).abs().sum() + pool(fixmaps['BEAM_B:B0']).abs().sum())}
    for k in fixmaps:
        if not k.startswith('BEAM_A:') or k == 'BEAM_A:B0':
            continue
        a = k.split(':', 1)[1]
        d = pool(fixmaps[f'BEAM_A:{a}']) - pool(fixmaps[f'BEAM_B:{a}'])
        out[a] = {'sep': float(d.abs().sum()) / den, 'err': float((d - ref).abs().sum()) / den}
    return out


def run_arms(pl, src, obj, n_half, seed, arms, nets, tabs):
    if src == 'light':
        return E.run_config(pl, obj, n_half, seed, arms, nets, tabs)
    return E.run_config(pl, light_fix(), n_half, seed, arms, nets, tabs, src='beam', beam=obj)


LIGHTS = ('FIX', 'H1', 'H2', 'H3')


def gate_b(pr, rep, smooth):
    """Physical qualification before learning. (1) composition accounting: the explicit composition B2 / B2f (interior-lattice
    state with exact object-local chords, all orders to the 1e-6 residual or ORD_MAX) closes its energy ledger, input = exit +
    absorbed + masked + lost + truncated (channel sum; the truncated trapped remainder is reported); (2) capacity: C0 (exact
    response truncated to the KB learned branches, paired with B0) reproduces the oracle. B2f agreement with the oracle (flux,
    path families) and the spatial fidelity of B2 / B2f / B3 / B4 are verdict inputs (V2, V4, V5), not prerequisites: the learned
    response is trained on exact object-local targets and does not use the lattice composition (development showed that the
    lattice state loses concentrated structure and, near the prism's TIR critical angle, moves flux between TT and TRT)."""
    g = pr['stageB']['gate']
    res = {'accounting_B2': {}, 'capacity_C0': {}, 'b2f_vs_oracle': {}, 'b2_closure_rel': {}, 'b2_truncated_share': {}}
    for c in LIGHTS:
        inf = rep['B'][c]['info']
        cl = {a: inf[a]['closure_rel'] for a in ('B2', 'B2f')}
        res['b2_closure_rel'][c] = cl
        res['b2_truncated_share'][c] = {a: sum(inf[a]['truncated']) / max(sum(inf[a]['input']), 1e-30) for a in ('B2', 'B2f')}
        res['accounting_B2'][c] = all(x <= g['b2_closure'] for x in cl.values())
        m = rep['B'][c]['metrics']['B2f']
        fam = [x for x, s_ in zip(m['fam_rel'], m['fam_share']) if x is not None and s_ >= 0.05]
        res['b2f_vs_oracle'][c] = abs(m['flux_rel']) <= g['b2_flux_rel'] and all(abs(x) <= g['b2_fam_rel'] for x in fam)
        m0 = rep['B'][c]['metrics']['C0']
        res['capacity_C0'][c] = abs(m0['flux_rel']) <= g['c0_flux_rel'] and m0['bias_3.125'] <= g['c0_bias3']
    res['ordinary_loss_B3'] = {c: rep['B'][c]['metrics']['B3']['bias_1.5625'] >= g['b3_loss_factor'] * rep['B'][c]['noise']['noise_1.5625'] for c in LIGHTS}
    res['pass'] = all(res['accounting_B2'].values()) and all(res['capacity_C0'].values())
    res['note'] = ('pass = B2 / B2f ledger closure and C0 capacity at the four lights; b2f_vs_oracle (V2 / V4 input) and '
                   'ordinary_loss_B3 are descriptive')
    return res


def gate_c(pr, rep, smooth):
    g = pr['stageC']['gate']
    seeds = pr['stageC']['seeds']
    res = {'validity': {}, 'accuracy': {}, 'beyond_C4': {}, 'corr_vs_ordinary': {}, 'scalar_vs_functional': {}, 'seed_spread': {}}
    for s in seeds:
        v = rep['C_train'][s]['val']
        ok = True
        for k, r in v.items():
            if r['tau_mean_target'] >= 0.02:
                ok &= abs(r['tau_mean_pred'] / r['tau_mean_target'] - 1) <= g['tau_mean_rel']
                ok &= g['pos_std_ratio'][0] <= r['pos_std_pred'] / max(r['pos_std_target'], 1e-12) <= g['pos_std_ratio'][1]
                if 'face_agree_w' in r and int(k) <= 1:
                    ok &= r['face_agree_w'] >= g['face_agree']
                if 'sp_ratio_w' in r:                                    # rough: predicted footprint spreads vs target moments
                    ok &= g['pos_std_ratio'][0] <= r['sp_ratio_w'] <= g['pos_std_ratio'][1]
                    ok &= g['pos_std_ratio'][0] <= r['sa_ratio_w'] <= g['pos_std_ratio'][1]
        ct = rep['C_train'][s]['contract']
        ok &= ct['homogeneity'] <= 1e-9 and ct['zero'] == 0.0 and ct['tau_min'] >= 0 and ct['finite']
        if smooth:
            ok &= ct['superposition'] <= 1e-9
        res['validity'][s] = bool(ok)
        acc = []
        for c in LIGHTS:
            m = rep['C'][c]['metrics'][f'C3_s{s}']
            acc.append(abs(m['flux_rel']) <= g['c3_flux_rel'] and m['bias_3.125'] <= g['c3_bias3'])
        res['accuracy'][s] = all(acc)
        # learned contribution beyond the correspondence-only control where internal reflection carries >= 10 % of the optical flux
        bc = []
        for c in LIGHTS:
            sh = rep['B'][c]['metrics']['B0']['fam_share']
            if sh[2] + sh[3] < 0.10:
                continue
            m3 = rep['C'][c]['metrics'][f'C3_s{s}']; m4 = rep['B'][c]['metrics']['C4']
            bc.append(m3['bias_3.125'] <= g['beyond_c4_ratio'] * m4['bias_3.125'] and abs(m3['flux_rel']) <= abs(m4['flux_rel']) / 3)
        res['beyond_C4'][s] = (all(bc), len(bc))
        res['corr_vs_ordinary'][s] = {
            'SRC': all(rep['C'][c]['metrics'][f'C3a_s{s}']['bias_1.5625'] < rep['C'][c]['metrics'][f'C2a_s{s}']['bias_1.5625'] for c in LIGHTS),
            'SRCF': all(rep['C'][c]['metrics'][f'C3af_s{s}']['bias_1.5625'] < rep['C'][c]['metrics'][f'C2af_s{s}']['bias_1.5625'] for c in LIGHTS)}
        res['scalar_vs_functional'][s] = all(rep['C'][c]['metrics'][f'C3a_s{s}']['bias_3.125'] < rep['B'][c]['metrics']['C1']['bias_3.125'] for c in LIGHTS)
    res['seed_spread'] = max(abs(rep['C'][c]['metrics'][f'C3_s{seeds[0]}']['bias_3.125'] - rep['C'][c]['metrics'][f'C3_s{seeds[1]}']['bias_3.125']) for c in LIGHTS)
    res['pass'] = all(res['validity'].values()) and all(res['accuracy'].values())
    res['note'] = ('pass = validity and accuracy for both seeds; beyond_C4, corr_vs_ordinary, scalar_vs_functional are the scoped comparison '
                   'outcomes (verdict inputs), evaluated where applicable')
    return res


# ================================================================================================ Stage D
def roi_masks(clsmap, opt_b0, n_img, frac, dil):
    recv = clsmap[..., 2] >= 0.999
    em = clsmap[..., 3] > 0
    for _ in range(dil):
        e2 = em.copy(); e2[1:] |= em[:-1]; e2[:-1] |= em[1:]; e2[:, 1:] |= em[:, :-1]; e2[:, :-1] |= em[:, 1:]; em = e2
    recv &= ~em
    o = opt_b0.sum(-1); nn = n_img.sum(-1)
    return recv, recv & (o >= frac * (nn + o))


def _pool(x, k):
    if k == 1:
        return x
    r = x.shape[0] // k
    return x[:r * k, :r * k].reshape(r, k, r, k, *x.shape[2:]).sum((1, 3))


def img_metrics(Dh, Qh, mask, k=1):
    """Dh: two independent halves of the difference field (N_h + OPT_h - Q_h) [res, res, 3]; relative to Q over the mask; noise is the
    half-difference of the difference field, bias = sqrt(max(L1^2 - noise^2, 0)). k: k x k pixel pooling (pooled cells fully inside)."""
    m = (_pool(mask.astype(float), k) >= k * k - 1e-9) if k > 1 else mask
    D0, D1 = _pool(Dh[0], k), _pool(Dh[1], k)
    den = _pool((Qh[0] + Qh[1]) / 2, k).sum(-1)[m].sum()
    L1 = float(np.abs((D0 + D1) / 2).sum(-1)[m].sum() / den)
    nz = float(np.abs(D0 - D1).sum(-1)[m].sum() / 2 / den)
    return {'relL1': L1, 'noise': nz, 'bias': math.sqrt(max(L1 * L1 - nz * nz, 0.0)), 'n_cells': int(m.sum())}


def stage_d(pr, name, edit=None):
    import render128 as R
    pd = pr['stageD']
    tag = name + ('_moved' if edit else '')
    out = CM.OUT / 'stageD' / tag; log = CM.Log(out / 'log.txt')
    pl = S.placement(name, edit)
    LT = light_fix()
    bcj = json.loads((CM.OUT / 'stageBC' / name / 'stageBC.json').read_text())
    learned_ok = bool(bcj.get('G_C', {}).get('pass', False))
    if edit:
        src = CM.OUT / 'stageE' / tag / 'maps_E.pt'
    else:
        src = CM.OUT / 'stageBC' / name / ('maps_BC.pt' if 'G_C' in bcj else 'maps_B.pt')
    maps = torch.load(src)
    # learned arms are rendered only for a fixture whose learned response qualified (G_C); physical arms always (attribution)
    arms = [a for a in pd['arms_physical'] if a in maps]
    if learned_ok:
        arms += [f'{b}_s{s}' for b in pd['arms_learned'] for s in pr['stageC']['seeds'] if f'{b}_s{s}' in maps]
    if edit:
        arms += [a for a in maps if a.startswith('stale:') and (learned_ok or a[len('stale:'):] in pd['arms_physical'])]
    rep = {'env': CM.env(), 'fixture': tag, 'placement': pl.ident(), 'learned_qualified_G_C': learned_ok, 'arms': arms,
           'maps_source': str(src.relative_to(CM.REPO)), 'maps_sha256': CM.sha_file(src), 'camera_check': {}, 'views': {}}
    for vi, cam in enumerate(pd['views']):
        rep['camera_check'][cam] = R.camera_check(pl, LT, cam)
        t0 = time.time()
        Qh = [R.reference_q(pl, LT, cam, pd['res'], pd['spp_q_half'], pd['seed_q'] + 10 * vi + h) for h in range(2)]
        tq = time.time() - t0; t0 = time.time()
        Nh = [R.native_n(pl, LT, cam, pd['res'], pd['spp_n_half'], pd['seed_n'] + 10 * vi + h) for h in range(2)]
        tn = time.time() - t0; t0 = time.time()
        rd = [R.opt_readout(pl, LT, cam, pd['res'], {a: maps[a] for a in arms}, pd['opt_spp1'], pd['opt_spp2'], pd['seed_opt'] + 10 * vi + h)
              for h in range(2)]
        to = time.time() - t0
        opt = [r[0] for r in rd]; clsmap = (rd[0][1] + rd[1][1]) / 2
        Q = (Qh[0] + Qh[1]) / 2; Nt = [x[..., 3, :] for x in Nh]; N = (Nt[0] + Nt[1]) / 2
        b0 = (opt[0]['B0'] + opt[1]['B0']).sum((0, 1)) / 2
        recv, roi = roi_masks(clsmap, b0, N, pd['roi_frac'], pd['emit_dilate'])
        qs = Q.sum(-1)[roi].sum()
        v = {'seconds': {'Q': tq, 'N': tn, 'opt_readout_all_arms': to}, 'roi_px': int(roi.sum()), 'recv_px': int(recv.sum()),
             'coverage_B0_over_QmN': float(b0.sum(-1)[roi].sum() / max((Q - N).sum(-1)[roi].sum(), 1e-30)),
             'opt_share_of_Q_roi': float(b0.sum(-1)[roi].sum() / qs),
             'residual_Q_minus_N_minus_B0_roi': float((Q - N - b0).sum(-1)[roi].sum() / qs),
             'native_events_share_roi': {k: float(((Nh[0][..., i, :] + Nh[1][..., i, :]) / 2).sum(-1)[roi].sum() / qs) for i, k in enumerate(('e1', 'e2', 'e3plus'))},
             'native_only': {'roi': img_metrics([Nt[h] - Qh[h] for h in range(2)], Qh, roi),
                             'roi_pool4': img_metrics([Nt[h] - Qh[h] for h in range(2)], Qh, roi, 4),
                             'recv': img_metrics([Nt[h] - Qh[h] for h in range(2)], Qh, recv)}, 'arms': {}}
        for a in arms:
            Dh = [Nt[h] + opt[h][a].sum((0, 1)) - Qh[h] for h in range(2)]
            Ch = [opt[h][a].sum((0, 1)) - opt[h]['B0'].sum((0, 1)) for h in range(2)]
            ob = (opt[0][a] + opt[1][a]) / 2
            mm = {'frame_roi': img_metrics(Dh, Qh, roi), 'frame_roi_pool4': img_metrics(Dh, Qh, roi, 4), 'frame_recv': img_metrics(Dh, Qh, recv),
                  'component_vs_B0_roi': float(np.abs((Ch[0] + Ch[1]) / 2).sum(-1)[roi].sum() / max(b0.sum(-1)[roi].sum(), 1e-30)),
                  'component_flux_ratio_roi': float(ob.sum((0, 1)).sum(-1)[roi].sum() / max(b0.sum(-1)[roi].sum(), 1e-30))}
            mm['readout_family_share'] = {f'{("OPT1", "OPT2")[r]}:{S.FAMS[k]}': float(ob[r, k].sum(-1)[roi].sum() / qs) for r in range(2) for k in range(S.NFAM)}
            r0 = {}
            for r in range(2):
                for k in range(S.NFAM):
                    e = min(2 + r + (0 if k == 0 else k + 1), 5)            # R0 events: R 2, TT 3, TRT 4, T R^k T k + 3 (>= 5); OPT2 + 1
                    key = f'R0_e{e}' + ('plus' if e == 5 else '')
                    r0[key] = r0.get(key, 0.0) + float(ob[r, k].sum(-1)[roi].sum() / qs)
            mm['event_classes'] = {**r0, 'R1_e2': float(ob[0].sum(0).sum(-1)[roi].sum() / qs), 'R1_e3': float(ob[1].sum(0).sum(-1)[roi].sum() / qs)}
            v['arms'][a] = mm
        rep['views'][cam] = v
        np.savez_compressed(out / f'images_{cam}.npz', Q0=Qh[0], Q1=Qh[1], N0=Nh[0], N1=Nh[1], cls=clsmap, roi=roi, recv=recv,
                            **{f'OPT{h}_{a.replace(":", "-")}': opt[h][a].astype(np.float32) for a in arms for h in range(2)})
        log(tag, cam, f'Q {tq:.0f}s N {tn:.0f}s opt {to:.0f}s', 'roi', v['roi_px'], 'coverage', round(v['coverage_B0_over_QmN'], 3),
            'share', round(v['opt_share_of_Q_roi'], 3), 'native', round(v['native_only']['roi']['bias'], 3),
            {a: round(v['arms'][a]['frame_roi']['bias'], 3) for a in arms})
        CM.throttle()
    rep['G_D'] = gate_d(pr, rep)
    log('G_D', rep['G_D'])
    rep['peak_gpu_bytes_stage'] = torch.cuda.max_memory_allocated()
    CM.jd(rep, out / 'stageD.json')
    return rep['G_D']['pass']


def recovery(v, arm, region):
    """Share of the oracle's frame improvement over native recovered by an arm: (b_N - b_arm) / (b_N - b_B0) on a region
    ('frame_roi_pool4' / 'frame_recv'); resolvable when b_N - b_B0 exceeds twice the native-only noise of that region."""
    key_n = 'roi_pool4' if region == 'frame_roi_pool4' else 'recv'
    bN = v['native_only'][key_n]['bias']; nN = v['native_only'][key_n]['noise']
    bB = v['arms']['B0'][region]['bias']; bA = v['arms'][arm][region]['bias']
    gap = bN - bB
    return {'b_native': bN, 'b_B0': bB, 'b_arm': bA, 'noise_native': nN, 'resolvable': gap > 2 * nN,
            'R': (bN - bA) / gap if gap > 0 else None}


def gate_d(pr, rep):
    g = pr['stageD']['gate']
    out = {'views': {}}
    for cam, v in rep['views'].items():
        ok_view = v['roi_px'] >= g['min_roi_px']
        r = {'roi_px_ok': ok_view, 'coverage_B0': v['coverage_B0_over_QmN'],
             'ownership_residual_nonneg': v['residual_Q_minus_N_minus_B0_roi'] >= -2 * v['native_only']['roi']['noise'], 'arms': {}}
        for a in v['arms']:
            if a == 'B0':
                continue
            r['arms'][a] = {'roi_pool4': recovery(v, a, 'frame_roi_pool4'), 'recv': recovery(v, a, 'frame_recv')}
        out['views'][cam] = r
    prim = pr['stageD']['primary_learned_arm']
    seeds = pr['stageC']['seeds']
    qual = [c for c, r in out['views'].items() if r['roi_px_ok']]
    out['qualified_views'] = qual
    out['ownership'] = all(out['views'][c]['ownership_residual_nonneg'] for c in out['views'])
    if not rep.get('learned_qualified_G_C', False) or not qual:
        out['rendered_learned'] = None
        out['pass'] = False
        out['note'] = 'learned response not qualified (G_C) or no view with a qualified ROI'
        return out
    rr = [out['views'][c]['arms'][f'{prim}_s{s}']['roi_pool4']['R'] for c in qual for s in seeds]
    out['rendered_learned'] = {'arm': prim, 'R_min': min(x for x in rr if x is not None) if any(x is not None for x in rr) else None,
                               'all_ge_pass': all(x is not None and x >= g['recovery_pass'] for x in rr),
                               'all_ge_conditional': all(x is not None and x >= g['recovery_conditional'] for x in rr)}
    out['pass'] = out['rendered_learned']['all_ge_pass'] and out['ownership']
    return out


# ================================================================================================ Stage E
def stage_e(pr, name):
    pe, pc, pb = pr['stageE'], pr['stageC'], pr['stageB']
    tag = name + '_moved'
    out = CM.OUT / 'stageE' / tag; log = CM.Log(out / 'log.txt')
    # prerequisites: learned (G_C) and rendered (G_D) qualification of the unmoved fixture
    pre = {}
    for st, fn, key in (('stageBC', 'stageBC.json', 'G_C'), ('stageD', 'stageD.json', 'G_D')):
        f_ = CM.OUT / st / name / fn
        pre[key] = bool(json.loads(f_.read_text()).get(key, {}).get('pass', False)) if f_.exists() else False
    if not all(pre.values()) and not (CM.DEV_MODE and os.environ.get('OPT128_FORCE_E') == '1'):
        CM.jd({'env': CM.env(), 'edit': tag, 'not_run': True, 'prerequisites': pre}, out / 'stageE.json')
        log('Stage E not run for', tag, pre)
        return False
    pl0 = S.placement(name); pl1 = S.placement(name, 'moved')
    rep = {'env': CM.env(), 'edit': tag, 'before': pl0.ident(), 'after': pl1.ident(),
           'domain_identity_unchanged': pl0.ident()['domain_hash'] == pl1.ident()['domain_hash']}
    src = CM.OUT / 'stageBC' / name
    bc = json.loads((src / 'stageBC.json').read_text())
    nets, hashes = {}, {}
    for s in pc['seeds']:
        ck = src / f'C3_seed{s}.pt'
        h0 = CM.sha_file(ck)
        net = L.Net(pl0.dom.alpha > 0).to(DEV); net.load_state_dict(torch.load(ck)); net.eval()
        nets[s] = net
        hashes[s] = {'checkpoint_sha256_stageC': bc['C_train'][str(s)]['checkpoint_sha256'], 'checkpoint_sha256_before': h0,
                     'param_hash_stageC': bc['C_train'][str(s)]['param_hash'], 'param_hash_loaded': L.param_hash(net)}
    # object-local intrinsic state is reused as stored (no rebuild under the rigid edit)
    tabs = {'C1': A.ScalarTable.from_table(pl1, torch.load(src / 'C1_table.pt'))}
    rep['C1_table'] = {'sha256_stageBC': bc['tables']['C1']['sha256'], 'sha256_loaded': CM.sha_file(src / 'C1_table.pt')}
    rep['C1_table']['unchanged'] = rep['C1_table']['sha256_stageBC'] == rep['C1_table']['sha256_loaded']
    arms, lnets = ['B0', 'B0a', 'B0af', 'C1', 'C4a'], {}
    for s in pc['seeds']:
        for pre, mode in (('C3', 'all'), ('C3a', 'all'), ('C2a', 'all'), ('C3af', 'all')):
            a = f'{pre}_s{s}'; arms.append(a); lnets[a] = L.Learned(pl1, nets[s], mode)
    t0 = time.time()
    res, info = run_arms(pl1, 'light', light_fix(), pb['n_half'], pe['seed'], arms, lnets, tabs)
    rep['run_seconds'] = time.time() - t0; rep['arm_seconds'] = info
    after = {}
    for s in pc['seeds']:
        ck = src / f'C3_seed{s}.pt'
        hashes[s]['checkpoint_sha256_after'] = CM.sha_file(ck); hashes[s]['param_hash_after'] = L.param_hash(nets[s])
        hashes[s]['frozen'] = (hashes[s]['checkpoint_sha256_after'] == hashes[s]['checkpoint_sha256_stageC'] and
                               hashes[s]['param_hash_after'] == hashes[s]['param_hash_stageC'] == hashes[s]['param_hash_loaded'])
    rep['frozen'] = hashes
    maps0 = torch.load(src / 'maps_BC.pt')
    ref1 = res['B0']; ref0 = maps0['B0']
    # stationary receivers whose optical signal changes: union of the T0 and T1 oracle 50 % flux cores (3.125 cm cells)
    f3 = S.scale_factor(3.125)
    r1 = S.flat_pool(ref1.mean(0)[:S.NFAM].sum(0).double(), f3).sum(-1); r0 = S.flat_pool(ref0[:S.NFAM].sum(0).double(), f3).sum(-1)
    c1, _ = E.core_mask(r1[:, None].expand(-1, 3)); c0, _ = E.core_mask(r0[:, None].expand(-1, 3))
    chg = c0 | c1
    rep['changed_cells'] = int(chg.sum())
    rep['signal_change_rel'] = float((r1 - r0).abs()[chg].sum() / r1[chg].sum())

    def region_err(est, ref_h):
        e = S.flat_pool(est[:S.NFAM].sum(0).double(), f3).sum(-1)
        r = S.flat_pool(ref_h.mean(0)[:S.NFAM].sum(0).double(), f3).sum(-1)
        return float((e - r).abs()[chg].sum() / r[chg].sum())
    rep['metrics'] = {}
    for a in arms:
        if a == 'B0':
            continue
        m = E.metrics(res[a], ref1)
        m['changed_region_relL1'] = region_err(res[a].mean(0), ref1)
        if a in maps0:
            m['stale_changed_region_relL1'] = region_err(maps0[a], ref1)
            m['stale_metrics'] = E.metrics(torch.stack([maps0[a]] * 2), ref1)
        rep['metrics'][a] = m
    rep['oracle_noise_changed_region'] = float((S.flat_pool((ref1[0] - ref1[1])[:S.NFAM].sum(0).double(), f3).sum(-1)).abs()[chg].sum() / 2 /
                                               S.flat_pool(ref1.mean(0)[:S.NFAM].sum(0).double(), f3).sum(-1)[chg].sum())
    rep['stale_B0_changed_region_relL1'] = region_err(ref0, ref1)
    g_ = pe['gate']
    prim = pr['stageD']['primary_learned_arm']
    rep['G_E'] = {s: {'frozen': hashes[s]['frozen'],
                      'reuse_vs_stale': rep['metrics'][f'{prim}_s{s}']['changed_region_relL1'] <= g_['reuse_vs_stale_ratio'] * rep['stale_B0_changed_region_relL1'],
                      'reuse_vs_T0_quality': rep['metrics'][f'{prim}_s{s}']['bias_3.125'] <= g_['t1_bias_factor'] * max(bc['C']['FIX']['metrics'][f'{prim}_s{s}']['bias_3.125'], g_['t1_bias_floor'])}
                  for s in pc['seeds']}
    rep['G_E']['domain_identity'] = rep['domain_identity_unchanged']
    rep['G_E']['c1_table_unchanged'] = rep['C1_table']['unchanged']
    rep['G_E']['pass'] = rep['domain_identity_unchanged'] and rep['C1_table']['unchanged'] and all(all(v.values()) for k, v in rep['G_E'].items() if isinstance(v, dict))
    torch.save({a: res[a].mean(0) for a in arms} | {f'stale:{a}': maps0[a] for a in arms if a in maps0}, out / 'maps_E.pt')
    rep['peak_gpu_bytes_stage'] = torch.cuda.max_memory_allocated()
    CM.jd(rep, out / 'stageE.json')
    log(tag, 'G_E', rep['G_E'], {a: round(m['changed_region_relL1'], 3) for a, m in rep['metrics'].items()}, 'stale B0', round(rep['stale_B0_changed_region_relL1'], 3))
    return rep['G_E']['pass']


if __name__ == '__main__':
    pr = CM.protocol()
    lt_ = pr['lattices']
    assert (lt_['KB'], tuple(lt_['SRC']), tuple(lt_['SRCF']), tuple(lt_['OUT']), tuple(lt_['OUTF']), lt_['ORD_MAX']) == \
        (A.KB, A.SRC, A.SRCF, A.OUT, A.OUTF, A.ORD_MAX), 'protocol lattices / KB differ from the implementation'
    st = sys.argv[1]
    if st == 'A':
        ok = stage_a(pr)
    elif st == 'BC':
        ok = stage_bc(pr, sys.argv[2])
    elif st == 'D':
        ok = stage_d(pr, sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    elif st == 'E':
        ok = stage_e(pr, sys.argv[2])
    else:
        raise SystemExit(f'unknown stage {st}')
    # Exit without interpreter teardown: Mitsuba / Dr.Jit 3.5 on Windows segfaults (rc 139) in jit_shutdown() on leaked
    # variables after every output has been written; the exit code must report the stage outcome, not that teardown.
    sys.stdout.flush(); sys.stderr.flush()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    os._exit(0 if ok else 3)
