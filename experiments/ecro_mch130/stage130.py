"""WL130 stage driver: A (tests, opaque regression, source diagnosis, BOUNCE reference), B (physical composable H2), T (interface
training), C (learned composition), D (rendering), E (frozen-weight rigid edit). Usage: python stage130.py <A|B|T|C|D|E|DE> [fixture]."""
import json, math, os, sys, time
import numpy as np
import torch

import common130 as CM
import optics128 as O
import ports128 as P
import scene128 as S
import arms128 as A
import evalbc128 as E8
import learn128 as L8
import response130 as RS
import compose130 as K
import couple130 as CP
import eval130 as EV
import learn130 as L

DT, DEV = O.DT, O.DEV
ARMS_B = ['B0', 'B1', 'B2', 'B3', 'B4', 'B4d', 'B4m']


# ------------------------------------------------------------------------------------------------ placements / configurations
def placement(name, edit=None):
    if name == 'SLAB' and edit == 'moved':
        pr = CM.protocol()['stageE']['slab_moved']
        return S.Placement('SLAB', O.slab_domain(), O.Rigid(O.rot_y(pr['yaw']), tuple(pr['t'])))
    return S.placement(name, edit)


def lights(pr):
    if CM.DEV_MODE:
        dl = S.sample_lights(1280001, 4, S.LIGHT_AVOID)
        return dl[0], [dl[1], dl[2], dl[3]]
    return S.FIX_LIGHT, S.held_lights()


def configs(pr, pl):
    fix, held = lights(pr)
    cf = [('FIX', 'light', fix)] + [(f'H{i + 1}', 'light', lt) for i, lt in enumerate(held)]
    beams, info = S.beam_pair(pl, **{k: v for k, v in pr['beams'].items() if k != 'rule'})
    cf += [('BEAM_A', 'beam', beams[0]), ('BEAM_B', 'beam', beams[1])]
    tinfo = None
    if pl.dom.name == 'PRISM':
        tb, tinfo = CP.tir_beams(pl, tuple(pr['tir_beams']['offsets_deg']))
        cf += [(f'TIR_{"P" if o > 0 else "M"}', 'beam', b) for o, b in zip(pr['tir_beams']['offsets_deg'], tb)]
    cf += [('BOUNCE', 'bounce', fix), ('MIX', 'mix', fix)]
    return cf, {'beam_pair': info, 'tir_beams': tinfo}


def room_state(pr, pl, lt):
    g = torch.Generator(device=DEV); g.manual_seed(pr['bounce']['room_seed'])
    t0 = time.time()
    rs = CP.RoomState(pl, lt, pr['bounce']['m_per_cell'], g)
    rs.seconds = time.time() - t0
    return rs


def ctx_for(pr, pl, nets=None, c3=None, c1=None):
    fix, _ = lights(pr)
    return {'lt': fix, 'room': room_state(pr, pl, fix), 'nets': nets or {}, 'c3': c3 or {}, 'c1': c1}


def wl128_c3(pl, name):
    src = CM.OPT128 / 'stageBC' / name
    out, hashes = {}, {}
    for s in (12801, 12802):
        ck = src / f'C3_seed{s}.pt'
        net = L8.Net(pl.dom.alpha > 0).to(DEV); net.load_state_dict(torch.load(ck)); net.eval()
        out[s] = L8.Learned(pl, net, 'all'); hashes[s] = {'sha256': CM.sha_file(ck), 'param_hash': L8.param_hash(net)}
    return out, hashes


def wl128_c1(pl, name):
    f = CM.OPT128 / 'stageBC' / name / 'C1_table.pt'
    return A.ScalarTable.from_table(pl, torch.load(f)), CM.sha_file(f)


def save_maps(res, path, keep=('maps', 'omaps', 'xb')):
    torch.save({a: {k: v for k, v in r.items() if k in keep} for a, r in res.items()}, path)


def evaluate(pr, pl, cf, arms, ctx, seed0, log, tag):
    rep, store = {}, {}
    nh = pr['stageB']['n_half']
    for ci, (cname, src, obj) in enumerate(cf):
        t0 = time.time()
        res, info = EV.run_config(pl, src, obj, nh, seed0 + 100 * ci, arms, ctx)
        rep[cname] = {'info': info, 'noise': E8.halves_noise(res['B0']['maps']), 'metrics': EV.arm_metrics(res, 'B0', pl.ports),
                      'B0_share': E8.metrics(res['B0']['maps'], res['B0']['maps'])['fam_share'], 'seconds': time.time() - t0}
        store[cname] = res
        log(tag, cname, f'{time.time() - t0:.0f}s', {a: round(m['bias_3.125'], 4) for a, m in rep[cname]['metrics'].items()})
        CM.throttle()
    return rep, store


# ================================================================================================ Stage A
def stage_a(pr):
    out = CM.OUT / 'stageA'; log = CM.Log(out / 'log.txt')
    pa = pr['stageA']
    rep = {'env': CM.env()}
    import tests130 as T
    nets = {r: L.train(r, pa['test_net_seed'] + r, 1 << 16, 1 << 13, 1500, M=32)[0] for r in (False, True)}
    rep['tests'] = T.run_all(nets)
    log('tests', rep['tests']['n_pass'], '/', rep['tests']['n'])
    import subprocess
    t0 = time.time()
    oj = out / 'opaque_regression.json'
    cp = subprocess.run([sys.executable, str(CM.HERE / 'opaque130.py'), str(oj)], cwd=str(CM.REPO), capture_output=True, text=True)
    (out / 'opaque_regression.log').write_text(cp.stdout + '\n' + cp.stderr, encoding='utf8')
    o = json.loads(oj.read_text()) if (cp.returncode == 0 and oj.exists()) else {}
    sm = o.get('summary', {})
    po = pa['gate_opaque']
    rep['opaque_regression'] = {'returncode': cp.returncode, 'seconds': time.time() - t0, 'json': str(oj.relative_to(CM.REPO)),
                                'summary': sm, 'pass': bool(sm) and sm['all_bitwise_b_y_T_given_e'] and sm['all_end_to_end_within_rerun_control']
                                and sm['all_params_unchanged'] and sm['all_digests_match_stored'] and sm['max_metric_rel_diff'] <= po['max_metric_rel_diff']}
    log('opaque regression', rep['opaque_regression']['pass'], f'{time.time() - t0:.0f}s')
    rep['source_diagnosis'] = {}
    rep['bounce_reference'] = {}
    fix, held = lights(pr)
    for fi, name in enumerate(pr['fixtures']):
        pl = placement(name)
        cf = [('FIX', lambda n, g, pl=pl: S.atoms(pl, fix, n, g)), ('H1', lambda n, g, pl=pl: S.atoms(pl, held[0], n, g))]
        beams, _ = S.beam_pair(pl, **{k: v for k, v in pr['beams'].items() if k != 'rule'})
        cf.append(('BEAM_A', lambda n, g, pl=pl, b=beams[0]: S.beam_atoms(pl, b, n, g)))
        if name == 'PRISM':
            tb, _ = CP.tir_beams(pl, tuple(pr['tir_beams']['offsets_deg']))
            cf += [('TIR_P', lambda n, g, pl=pl, b=tb[0]: S.beam_atoms(pl, b, n, g)), ('TIR_M', lambda n, g, pl=pl, b=tb[1]: S.beam_atoms(pl, b, n, g))]
        cf.append(('BOUNCE', lambda n, g, pl=pl: CP.bounce_atoms(pl, fix, n, g, None)))
        import diag130 as D
        rep['source_diagnosis'][name] = {}
        for ci, (cname, fn) in enumerate(cf):
            t0 = time.time()
            r = D.run(pl, fn, fix, pa['n_half_diag'], pa['seed_diag'] + 1000 * fi + 10 * ci)
            r['seconds'] = time.time() - t0
            rep['source_diagnosis'][name][cname] = r
            log('diag', name, cname, f'{r["seconds"]:.0f}s', {a: round(v['bias_3.125'], 3) for a, v in r.items() if isinstance(v, dict) and 'bias_3.125' in v})
            CM.throttle()
        # BOUNCE reference qualification: per-hit gather estimator (B0 input) vs the independent forward estimator
        t0 = time.time()
        maps = {k: E8.zero_maps() for k in ('gather', 'forward')}
        for h in range(2):
            for key in maps:
                g = torch.Generator(device=DEV); g.manual_seed(pa['seed_bounce'] + 1000 * fi + 2 * h + (key == 'forward'))
                ga = torch.Generator(device=DEV); ga.manual_seed(pa['seed_bounce'] + 1000 * fi + 2 * h + 500)
                sk = A.Sink(pl, fix, maps[key][h])
                n_tot = pa['n_half_bounce_gather'] if key == 'gather' else pa['n_half_bounce_forward']
                done = 0
                while done < n_tot:
                    nb = min(1 << 21, n_tot - done)
                    if key == 'gather':
                        Pb, f, d_in, flux = CP.bounce_atoms(pl, fix, nb, g, None); flux = flux * (nb / n_tot)
                    else:
                        Pb, f, d_in, flux = CP.bounce_forward(pl, fix, nb, g); flux = flux * (nb / n_tot)
                    A.arm_b0(pl, sk, Pb, f, d_in, flux, ga)
                    done += nb
        m = E8.metrics(maps['forward'], maps['gather'])
        g_ = pa['gate_bounce']
        rb = {'metrics_forward_vs_gather': m, 'noise_gather': E8.halves_noise(maps['gather']), 'noise_forward': E8.halves_noise(maps['forward']),
              'seconds': time.time() - t0}
        rb['gate'] = {'flux': abs(m['flux_rel']) <= g_['flux_rel'], 'bias25': m['bias_25.0'] <= g_['bias_25.0'], 'bias6': m['bias_6.25'] <= g_['bias_6.25']}
        rb['gate']['pass'] = all(rb['gate'].values())
        rep['bounce_reference'][name] = rb
        log('bounce reference', name, 'flux', round(m['flux_rel'], 4), 'bias6', round(m['bias_6.25'], 4), 'bias25', round(m['bias_25.0'], 4), rb['gate'])
    rep['G_A'] = {'tests': rep['tests']['n_pass'] == rep['tests']['n'],
                  'opaque': rep['opaque_regression']['pass'],
                  'bounce_reference': {k: v['gate']['pass'] for k, v in rep['bounce_reference'].items()}}
    rep['G_A']['pass'] = rep['G_A']['tests'] and rep['G_A']['opaque'] and all(rep['G_A']['bounce_reference'].values())
    rep['peak_gpu_bytes_stage'] = torch.cuda.max_memory_allocated()
    CM.jd(rep, out / 'stageA.json')
    log('G_A', rep['G_A'])
    return rep['G_A']['pass']


# ================================================================================================ Stage B
def stage_b(pr, name):
    out = CM.OUT / 'stageB' / name; log = CM.Log(out / 'log.txt')
    pl = placement(name)
    cf, cinfo = configs(pr, pl)
    ctx = ctx_for(pr, pl)
    rep = {'env': CM.env(), 'fixture': name, 'placement': pl.ident(), 'config_info': cinfo, 'configs': {c[0]: c[2] for c in cf},
           'room_state': {'seconds': ctx['room'].seconds, 'bytes': ctx['room'].L.numel() * 8, 'sha': CM.sha_obj(ctx['room'].L.cpu().numpy().round(12).tolist()[:64])}}
    rep['B'], store = evaluate(pr, pl, cf, ARMS_B, ctx, pr['stageB']['seed'], log, 'B')
    save_maps({f'{c}:{a}': r for c, rr in store.items() for a, r in rr.items() if c in ('FIX', 'BOUNCE', 'MIX', 'BEAM_A', 'BEAM_B')}, out / 'maps_B.pt')
    rep['beam_separation'] = beam_sep({a: (store['BEAM_A'][a]['maps'].mean(0), store['BEAM_B'][a]['maps'].mean(0)) for a in ARMS_B if a != 'B1'})
    rep['G_B'] = gate_b(pr, rep)
    log('G_B', rep['G_B'])
    rep['peak_gpu_bytes_stage'] = torch.cuda.max_memory_allocated()
    CM.jd(rep, out / 'stageB.json')
    return rep['G_B']['pass']


def gate_b(pr, rep):
    g = pr['stageB']['gate']
    res = {'equivalence_B4_B0': {}, 'bounce_B4': {}, 'closure': {}}
    for c, r in rep['B'].items():
        m = r['metrics']['B4']
        if c in ('BOUNCE', 'MIX'):
            res['bounce_B4'][c] = abs(m['flux_rel']) <= g['bounce_flux_rel'] and m['bias_25.0'] <= g['bounce_bias25']
        else:
            res['equivalence_B4_B0'][c] = abs(m['flux_rel']) <= g['equiv'] and m['L1_3.125'] <= g['equiv']
        res['closure'][c] = all((r['info'][a]['ledger'] or {}).get('closure_rel', 0.0) <= g['closure'] for a in ('B0', 'B2', 'B3', 'B4', 'B4d', 'B4m'))
    res['pass'] = all(res['equivalence_B4_B0'].values()) and all(res['bounce_B4'].values()) and all(res['closure'].values())
    return res


# ================================================================================================ Stage T (interface training)
def stage_t(pr):
    out = CM.OUT / 'stageT'; log = CM.Log(out / 'log.txt')
    pt = pr['stageT']
    rep = {'env': CM.env(), 'materials': {}}
    for mat, rough in (('SMOOTH', False), ('ROUGH', True)):
        rep['materials'][mat] = {}
        for s in pt['seeds']:
            torch.cuda.reset_peak_memory_stats()
            net, tr = L.train(rough, s, pt['n_train'], pt['n_val'], pt['steps'], batch=pt['batch'], lr=pt['lr'], M=pt['M_tau'], log=log)
            ck = out / f'C2_{mat}_seed{s}.pt'
            torch.save(net.state_dict(), ck)
            tr['checkpoint'] = str(ck.relative_to(CM.REPO)); tr['checkpoint_sha256'] = CM.sha_file(ck)
            tr['peak_gpu_bytes_training'] = torch.cuda.max_memory_allocated()
            tr['interface'] = L.interface_eval(net, rough, M=pt['M_eval'], n_grid=pt['n_grid'])
            tr['gate'] = gate_t(pr, tr['interface'], rough)
            rep['materials'][mat][s] = tr
            log(mat, s, f'{tr["seconds"]:.0f}s', 'gate', tr['gate'])
    rep['G_T'] = {f'{m}:{s}': v['gate']['pass'] for m, d in rep['materials'].items() for s, v in d.items()}
    rep['G_T']['pass'] = all(rep['G_T'].values())
    CM.jd(rep, out / 'stageT.json')
    log('G_T', rep['G_T'])
    return rep['G_T']['pass']


def gate_t(pr, ev, rough):
    g = pr['stageT']['gate']['rough' if rough else 'smooth']
    ok = {}
    for b in ('K_ee', 'K_ie', 'K_ii', 'K_ei'):
        r = ev[b]
        ok[f'{b}_mae'] = r['mae'] <= g['mae']
        ok[f'{b}_max'] = r['max_abs'] <= g['max_abs']
        ok[f'{b}_noncollapse'] = g['std_ratio'][0] <= r['pred_std'] / max(r['target_std'], 1e-12) <= g['std_ratio'][1]
        if 'near_critical_mae' in r:
            ok[f'{b}_near_critical'] = r['near_critical_mae'] <= g['near_critical_mae']
        if rough:
            ok[f'{b}_lobe_q50'] = r['lobe_q50_mae_deg'] <= g['lobe_q50_rel'] * r['lobe_q50_target_deg']
            ok[f'{b}_lobe_q90'] = r['lobe_q90_mae_deg'] <= g['lobe_q90_rel'] * r['lobe_q90_target_deg']
    ok['passive'] = ev['passive_max_total'] <= 1 + 1e-6
    if not rough:
        ok['tir_no_transmission'] = ev['tir_transmission_max'] == 0.0
    ok['pass'] = all(ok.values())
    return ok


def load_nets(pr, rough):
    out, hashes = {}, {}
    mat = 'ROUGH' if rough else 'SMOOTH'
    for s in pr['stageT']['seeds']:
        ck = CM.OUT / 'stageT' / f'C2_{mat}_seed{s}.pt'
        net = RS.Net(rough).to(DEV); net.load_state_dict(torch.load(ck)); net.eval()
        out[s] = net; hashes[s] = {'sha256': CM.sha_file(ck), 'param_hash': L.param_hash(net)}
    return out, hashes


def bench(pr, out):
    """Resource micro-benchmarks (uncontended): one boundary-response evaluation and one internal coupling flight on 2^20 atoms,
    composition cost by order, state sizes, parameters."""
    res = {}
    for name in pr['fixtures']:
        pl = placement(name)
        g = torch.Generator(device=DEV); g.manual_seed(5)
        Pb, f, d_in, flux = S.atoms(pl, S.FIX_LIGHT, 1 << 21, g)
        Pb, f, d_in, flux = Pb[:1 << 20], f[:1 << 20], d_in[:1 << 20], flux[:1 << 20]
        nets, _ = load_nets(pr, pl.dom.alpha > 0)
        r = {'n_atoms': int(Pb.shape[0]), 'atom_bytes': int(Pb.shape[0]) * (3 + 1 + 3 + 3) * 8}
        n0 = pl.dom.normal(Pb, f)
        for key, Kr in (('phys', RS.PhysK(pl.dom)), ('learn', RS.LearnK(pl.dom, nets[pr['stageT']['seeds'][0]])), ('prior', RS.PriorK(pl.dom))):
            ts = []
            for _ in range(5):
                torch.cuda.synchronize(); t0 = time.perf_counter(); Kr.interact(d_in, n0, False, g); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
            r[f'K_{key}_ms'] = 1000 * float(np.median(ts))
        _, w_t, _ = O.smooth_interact(d_in, n0, False, pl.dom.ior)
        ts = []
        for _ in range(5):
            torch.cuda.synchronize(); t0 = time.perf_counter(); pl.dom.leave(Pb, w_t); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
        r['C_int_ms'] = 1000 * float(np.median(ts))
        maps, omaps, xb = K.new_sink(pl, S.FIX_LIGHT, 1)

        class NullSink:
            def put(self, *a, **k):
                pass
        for key, Kr in (('phys', RS.PhysK(pl.dom)), ('learn', RS.LearnK(pl.dom, nets[pr['stageT']['seeds'][0]]))):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            led = K.compose_atoms(pl, Kr, NullSink(), Pb, f, d_in, flux, g)
            torch.cuda.synchronize()
            r[f'compose_{key}_s_no_receivers'] = time.perf_counter() - t0
            r[f'compose_{key}_orders'] = led.orders
        res[name] = r
    res['params'] = {m: sum(p.numel() for p in RS.Net(m == 'ROUGH').parameters()) for m in ('SMOOTH', 'ROUGH')}
    res['peak_gpu_bytes'] = torch.cuda.max_memory_allocated()
    return res


# ================================================================================================ Stage C
def c_arms(pr):
    return ['B0', 'B4', 'C1'] + [f'C2_s{s}' for s in pr['stageT']['seeds']] + ['C3_s12801', 'C3_s12802', 'C4']


def stage_c(pr, name):
    out = CM.OUT / 'stageC' / name; log = CM.Log(out / 'log.txt')
    pl = placement(name)
    bj = json.loads((CM.OUT / 'stageB' / name / 'stageB.json').read_text())
    tj = json.loads((CM.OUT / 'stageT' / 'stageT.json').read_text())
    mat = 'ROUGH' if pl.dom.alpha > 0 else 'SMOOTH'
    pre = {'G_B': bool(bj['G_B']['pass']), f'G_T_{mat}': all(bool(tj['G_T'].get(f'{mat}:{s}', False)) for s in pr['stageT']['seeds'])}
    if not all(pre.values()):
        CM.jd({'env': CM.env(), 'not_run': True, 'prerequisites': pre}, out / 'stageC.json')
        log('Stage C not run', pre)
        return False
    nets, nh = load_nets(pr, pl.dom.alpha > 0)
    c3, c3h = wl128_c3(pl, name)
    c1, c1h = wl128_c1(pl, name)
    cf, cinfo = configs(pr, pl)
    ctx = ctx_for(pr, pl, nets, c3, c1)
    rep = {'env': CM.env(), 'fixture': name, 'placement': pl.ident(), 'config_info': cinfo, 'nets': nh, 'c3': c3h, 'c1_sha256': c1h,
           'prerequisites': pre}
    arms = c_arms(pr)
    rep['C'], store = evaluate(pr, pl, cf, arms, ctx, pr['stageB']['seed'], log, 'C')
    rep['b0_repro'] = {}
    mb = torch.load(CM.OUT / 'stageB' / name / 'maps_B.pt')
    for c in ('FIX', 'BOUNCE', 'MIX'):
        a0 = store[c]['B0']['maps']; b0 = mb[f'{c}:B0']['maps']
        rep['b0_repro'][c] = float((a0 - b0).abs().sum() / b0.abs().sum())
    rep['vs_capacity'] = {}
    for c in store:
        rep['vs_capacity'][c] = {}
        for a in arms:
            if a in ('B0', 'B4'):
                continue
            m = E8.metrics(store[c][a]['maps'], store[c]['B4']['maps'])
            rep['vs_capacity'][c][a] = {'flux_rel': m['flux_rel'], 'bias_3.125': m['bias_3.125'], 'fam_bias3': m['fam_bias3']}
    rep['beam_separation'] = beam_sep({a: (store['BEAM_A'][a]['maps'].mean(0), store['BEAM_B'][a]['maps'].mean(0)) for a in arms})
    log('beam separation', rep['beam_separation'])
    save_maps({f'{c}:{a}': r for c, rr in store.items() for a, r in rr.items() if c in ('FIX', 'BOUNCE', 'MIX')}, out / 'maps_C.pt')
    rep['G_C'] = gate_c(pr, rep, pl.dom.alpha > 0)
    log('G_C', rep['G_C'])
    rep['peak_gpu_bytes_stage'] = torch.cuda.max_memory_allocated()
    CM.jd(rep, out / 'stageC.json')
    return rep['G_C']['pass']


def beam_sep(pairs):
    f3 = S.scale_factor(3.125)
    pool = lambda m: S.flat_pool(m[:S.NFAM].sum(0).double().to(DEV), f3).sum(-1)
    ref = pool(pairs['B0'][0]) - pool(pairs['B0'][1])
    den = float(ref.abs().sum())
    out = {'oracle_sep_flux_fraction': den / float(pool(pairs['B0'][0]).abs().sum() + pool(pairs['B0'][1]).abs().sum())}
    for a, (x, y) in pairs.items():
        if a == 'B0':
            continue
        d = pool(x) - pool(y)
        out[a] = {'sep': float(d.abs().sum()) / den, 'err': float((d - ref).abs().sum()) / den}
    return out


def gate_c(pr, rep, rough):
    g = pr['stageC']['gate']
    gg = g['rough' if rough else 'smooth']
    seeds = pr['stageT']['seeds']
    res = {}
    for s in seeds:
        a = f'C2_s{s}'
        acc, fam, orders, beyond = {}, {}, {}, {}
        for c in pr['stageC']['accuracy_configs']:
            # light / beam configurations: vs the exact oracle B0; BOUNCE / MIX: vs the physical capacity B4 on the same state (the
            # opaque cell state is common to B4 and C2; its own error vs B0 is gated under G_B and reported in the metrics)
            m = rep['C'][c]['metrics'][a] if c not in ('BOUNCE', 'MIX') else {**rep['vs_capacity'][c][a], 'orders': rep['C'][c]['metrics'][a].get('orders', [])}
            acc[c] = abs(m['flux_rel']) <= gg['flux_rel'] and m['bias_3.125'] <= gg['bias3']
            sh = rep['C'][c]['B0_share']
            fam[c] = all(fb is None or sh[k] < 0.05 or fb <= gg['fam_bias3'] for k, fb in enumerate(m['fam_bias3']) if k >= 2)
            ob4 = {r['group']: r for r in rep['C'][c]['metrics']['B4'].get('orders', [])}      # per-order flux relative to B4 (same state)
            orders[c] = all(abs((1 + r['flux_rel']) / (1 + ob4[r['group']]['flux_rel']) - 1) <= gg['order_flux_rel'] + 2 * r.get('flux_noise', 0.0)
                            for r in m.get('orders', []) if r['share'] >= 0.01 and 'flux_rel' in r and 'flux_rel' in ob4.get(r['group'], {}))
            if sh[2] + sh[3] >= 0.10:
                m4 = rep['C'][c]['metrics']['C4'] if c not in ('BOUNCE', 'MIX') else rep['vs_capacity'][c]['C4']
                beyond[c] = m['bias_3.125'] <= g['beyond_c4_ratio'] * m4['bias_3.125']
        res[a] = {'accuracy': acc, 'internal_families': fam, 'orders': orders, 'beyond_C4': beyond,
                  'pass': all(acc.values()) and all(fam.values()) and all(orders.values()) and all(beyond.values())}
    res['seed_spread_bias3'] = max(abs(rep['C'][c]['metrics'][f'C2_s{seeds[0]}']['bias_3.125'] - rep['C'][c]['metrics'][f'C2_s{seeds[1]}']['bias_3.125'])
                                   for c in pr['stageC']['accuracy_configs'])
    res['pass'] = all(res[f'C2_s{s}']['pass'] for s in seeds)
    return res


# ================================================================================================ Stage D
def stage_d(pr, name, edit=None):
    import render128 as R
    pd = pr['stageD']
    tag = name + ('_moved' if edit else '')
    out = CM.OUT / 'stageD' / tag; log = CM.Log(out / 'log.txt')
    pl = placement(name, edit)
    fix, _ = lights(pr)
    if edit:
        srcj = CM.OUT / 'stageE' / tag / 'stageE.json'
        ok = srcj.exists() and bool(json.loads(srcj.read_text()).get('G_E', {}).get('pass', False))
        me = CM.OUT / 'stageE' / tag / 'maps_E.pt'
        if not me.exists():
            CM.jd({'env': CM.env(), 'fixture': tag, 'not_run': True, 'reason': 'Stage E did not run (prerequisites)'}, out / 'stageD.json')
            log('moved-scene Stage D not run', tag)
            return False
        maps = torch.load(me)
    else:
        srcj = CM.OUT / 'stageC' / name / 'stageC.json'
        ok = srcj.exists() and bool(json.loads(srcj.read_text()).get('G_C', {}).get('pass', False))
        mc = CM.OUT / 'stageC' / name / 'maps_C.pt'
        maps = torch.load(mc) if mc.exists() else {}
        mb = torch.load(CM.OUT / 'stageB' / name / 'maps_B.pt')
        maps.update({k: v for k, v in mb.items() if k.split(':')[1] in ('B3', 'B2') or (k.split(':')[1] in ('B0', 'B4') and k not in maps)})
    learned_arms = [a for a in pd['arms'] if a.startswith('C2')]
    arms = [a for a in pd['arms'] if (ok or a not in learned_arms) and f'FIX:{a}' in maps]
    est = {}
    for a in arms:
        est[a] = maps[f'FIX:{a}']['maps'].mean(0)
        if f'BOUNCE:{a}' in maps:
            est[f'{a}+BOUNCE'] = est[a] + maps[f'BOUNCE:{a}']['maps'].mean(0)
    if edit:
        for a in arms:
            if f'stale:FIX:{a}' in maps:
                est[f'stale:{a}'] = maps[f'stale:FIX:{a}']['maps'].mean(0)
    rep = {'env': CM.env(), 'fixture': tag, 'placement': pl.ident(), 'learned_qualified': ok, 'arms': list(est), 'views': {}}
    # references: WL128 Stage D images where the placement / light / camera / resolution are identical, else rendered here
    ref_dir = CM.OPT128 / 'stageD' / tag
    for vi, cam in enumerate(pd['views']):
        t0 = time.time()
        f128 = ref_dir / f'images_{cam}.npz'
        reuse = False
        if f128.exists():
            j128 = json.loads((ref_dir / 'stageD.json').read_text())
            reuse = j128['placement'] == json.loads(json.dumps(pl.ident()))     # Amendment 1: compare in JSON form (tuples vs lists)
        if reuse and not CM.DEV_MODE:
            z = np.load(f128)
            Qh = [z['Q0'], z['Q1']]; Nh = [z['N0'], z['N1']]
            rep['views'].setdefault(cam, {})['reference'] = {'source': str(f128.relative_to(CM.REPO)), 'sha256': CM.sha_file(f128)}
        else:
            Qh = [R.reference_q(pl, fix, cam, pd['res'], pd['spp_q_half'], pd['seed_q'] + 10 * vi + h) for h in range(2)]
            Nh = [R.native_n(pl, fix, cam, pd['res'], pd['spp_n_half'], pd['seed_n'] + 10 * vi + h) for h in range(2)]
            rep['views'].setdefault(cam, {})['reference'] = {'source': 'rendered (stage130)'}
        tq = time.time() - t0; t0 = time.time()
        rd = [R.opt_readout(pl, fix, cam, pd['res'], est, pd['opt_spp1'], pd['opt_spp2'], pd['seed_opt'] + 10 * vi + h) for h in range(2)]
        to = time.time() - t0
        opt = [r[0] for r in rd]; clsmap = (rd[0][1] + rd[1][1]) / 2
        Q = (Qh[0] + Qh[1]) / 2; Nt = [x[..., 3, :] for x in Nh]; N = (Nt[0] + Nt[1]) / 2
        import stage128 as ST8
        v = rep['views'][cam]
        v['seconds'] = {'reference_or_load': tq, 'opt_readout_all_arms': to}
        for variant in ('', '+BOUNCE'):
            b0 = (opt[0]['B0' + variant] + opt[1]['B0' + variant]).sum((0, 1)) / 2
            recv, roi = ST8.roi_masks(clsmap, (opt[0]['B0'] + opt[1]['B0']).sum((0, 1)) / 2, N, pd['roi_frac'], pd['emit_dilate'])
            qs = Q.sum(-1)[roi].sum()
            vv = {'roi_px': int(roi.sum()), 'recv_px': int(recv.sum()),
                  'native_events_share_roi': {k: float(((Nh[0][..., i, :] + Nh[1][..., i, :]) / 2).sum(-1)[roi].sum() / qs) for i, k in enumerate(('e1', 'e2', 'e3plus'))},
                  'opt_share_of_Q_roi': float(b0.sum(-1)[roi].sum() / qs), 'coverage_B0_over_QmN': float(b0.sum(-1)[roi].sum() / max((Q - N).sum(-1)[roi].sum(), 1e-30)),
                  'coverage_B0_over_QmN_recv': float(b0.sum(-1)[recv].sum() / max((Q - N).sum(-1)[recv].sum(), 1e-30)),
                  'residual_Q_minus_N_minus_B0_roi': float((Q - N - b0).sum(-1)[roi].sum() / qs),
                  'native_only': {'roi_pool4': ST8.img_metrics([Nt[h] - Qh[h] for h in range(2)], Qh, roi, 4),
                                  'recv': ST8.img_metrics([Nt[h] - Qh[h] for h in range(2)], Qh, recv)}, 'arms': {}}
            for a in est:
                if not a.endswith(variant) or (variant == '' and a.endswith('+BOUNCE')):
                    continue
                Dh = [Nt[h] + opt[h][a].sum((0, 1)) - Qh[h] for h in range(2)]
                ob = (opt[0][a] + opt[1][a]) / 2
                vv['arms'][a] = {'frame_roi_pool4': ST8.img_metrics(Dh, Qh, roi, 4), 'frame_recv': ST8.img_metrics(Dh, Qh, recv),
                                 'frame_roi': ST8.img_metrics(Dh, Qh, roi),
                                 'component_flux_ratio_roi': float(ob.sum((0, 1)).sum(-1)[roi].sum() / max(b0.sum(-1)[roi].sum(), 1e-30)),
                                 'family_share_roi': {f'{("OPT1", "OPT2")[r]}:{S.FAMS[k]}': float(ob[r, k].sum(-1)[roi].sum() / qs) for r in range(2) for k in range(S.NFAM)}}
            for a in list(vv['arms']):
                vv['arms'][a]['recovery'] = {reg: rec(vv, a, 'B0' + variant, reg) for reg in ('frame_roi_pool4', 'frame_recv')}
            v['frame' + (variant or '')] = vv
        refs = {} if 'sha256' in v['reference'] else {'Q0': Qh[0], 'Q1': Qh[1], 'N0': Nh[0], 'N1': Nh[1]}     # rendered here: keep the reference
        np.savez_compressed(out / f'images_{cam}.npz', cls=clsmap, roi=roi, recv=recv, **refs, **{f'OPT{h}_{a.replace(":", "-").replace("+", "p")}': opt[h][a].astype(np.float32) for a in est for h in range(2)})
        log(tag, cam, f'ref {tq:.0f}s opt {to:.0f}s', 'coverage', round(v['frame']['coverage_B0_over_QmN'], 3), '->', round(v['frame+BOUNCE']['coverage_B0_over_QmN'], 3),
            {a: round(x['frame_roi_pool4']['bias'], 3) for a, x in v['frame+BOUNCE']['arms'].items()})
        CM.throttle()
    rep['G_D'] = gate_d(pr, rep)
    log('G_D', rep['G_D'])
    CM.jd(rep, out / 'stageD.json')
    return rep['G_D']['pass']


def rec(vv, arm, ref, region):
    key_n = 'roi_pool4' if region == 'frame_roi_pool4' else 'recv'
    bN = vv['native_only'][key_n]['bias']; nN = vv['native_only'][key_n]['noise']
    bB = vv['arms'][ref][region]['bias']; bA = vv['arms'][arm][region]['bias']
    gap = bN - bB
    return {'b_native': bN, 'b_ref': bB, 'b_arm': bA, 'noise_native': nN, 'resolvable': gap > 2 * nN, 'R': (bN - bA) / gap if gap > 0 else None}


def gate_d(pr, rep):
    g = pr['stageD']['gate']
    seeds = pr['stageT']['seeds']
    out = {'views': {}}
    for cam, v in rep['views'].items():
        r = {}
        for fr in ('frame', 'frame+BOUNCE'):
            vv = v[fr]
            suf = '' if fr == 'frame' else '+BOUNCE'
            r[fr] = {'roi_ok': vv['roi_px'] >= g['min_roi_px'],
                     'ownership': vv['residual_Q_minus_N_minus_B0_roi'] >= -2 * vv['native_only']['roi_pool4']['noise'],
                     'R_C2': {s: (vv['arms'].get(f'C2_s{s}{suf}', {}).get('recovery', {}).get('frame_roi_pool4', {}) or {}).get('R') for s in seeds}}
        out['views'][cam] = r
    if not rep['learned_qualified']:
        out['pass'] = False; out['note'] = 'learned composition not qualified (G_C / G_E): learned arms not rendered'
        return out
    for fr in ('frame', 'frame+BOUNCE'):
        rr = [out['views'][c][fr]['R_C2'][s] for c in out['views'] if out['views'][c][fr]['roi_ok'] for s in seeds]
        out[fr] = {'R_min': min([x for x in rr if x is not None], default=None), 'n': len(rr),
                   'pass': bool(rr) and all(x is not None and x >= g['recovery_pass'] for x in rr),
                   'conditional': bool(rr) and all(x is not None and x >= g['recovery_conditional'] for x in rr),
                   'ownership': all(out['views'][c][fr]['ownership'] for c in out['views'])}
    out['pass'] = out['frame']['pass'] and out['frame']['ownership'] and out['frame+BOUNCE']['pass'] and out['frame+BOUNCE']['ownership']
    return out


# ================================================================================================ Stage E
def stage_e(pr, name):
    pe = pr['stageE']
    tag = name + '_moved'
    out = CM.OUT / 'stageE' / tag; log = CM.Log(out / 'log.txt')
    pre = {}
    for st, fn, key in (('stageC', 'stageC.json', 'G_C'), ('stageD', 'stageD.json', 'G_D')):
        f_ = CM.OUT / st / name / fn
        pre[key] = bool(json.loads(f_.read_text()).get(key, {}).get('pass', False)) if f_.exists() else False
    pre['maps_C'] = (CM.OUT / 'stageC' / name / 'maps_C.pt').exists()
    if not pre['maps_C'] or (not all(pre.values()) and not (CM.DEV_MODE and os.environ.get('MCH130_FORCE_E') == '1')):
        CM.jd({'env': CM.env(), 'edit': tag, 'not_run': True, 'prerequisites': pre}, out / 'stageE.json')
        log('Stage E not run for', tag, pre)
        return False
    pl0 = placement(name); pl1 = placement(name, 'moved')
    rep = {'env': CM.env(), 'edit': tag, 'before': pl0.ident(), 'after': pl1.ident(), 'prerequisites': pre,
           'domain_identity_unchanged': pl0.ident()['domain_hash'] == pl1.ident()['domain_hash'], 'in_room': S.domain_in_room(pl1)}
    nets, nh0 = load_nets(pr, pl0.dom.alpha > 0)
    tj = json.loads((CM.OUT / 'stageT' / 'stageT.json').read_text())
    mat = 'ROUGH' if pl0.dom.alpha > 0 else 'SMOOTH'
    c3, c3h = wl128_c3(pl1, name)
    c1, c1h = wl128_c1(pl1, name)
    t0 = time.time(); ctx = ctx_for(pr, pl1, nets, c3, c1); t_upd = time.time() - t0
    rep['update_cost'] = {'room_state_seconds': ctx['room'].seconds, 'total_context_seconds': t_upd,
                          'internal_relation': 'object-local convex domain reused unchanged (no rebuild)', 'learned_params': 'frozen (no rebuild)'}
    fix, _ = lights(pr)
    cf = [('FIX', 'light', fix), ('BOUNCE', 'bounce', fix)]
    arms = ['B0', 'B4', 'C1'] + [f'C2_s{s}' for s in pr['stageT']['seeds']] + ['C3_s12801', 'C3_s12802']
    rep['E'], store = evaluate(pr, pl1, cf, arms, ctx, pe['seed'], log, 'E')
    frozen = {}
    for s in pr['stageT']['seeds']:
        ck = CM.OUT / 'stageT' / f'C2_{mat}_seed{s}.pt'
        frozen[s] = {'stageT_param_hash': tj['materials'][mat][str(s)]['param_hash'], 'stageT_sha256': tj['materials'][mat][str(s)]['checkpoint_sha256'],
                     'loaded_param_hash': nh0[s]['param_hash'], 'after_param_hash': L.param_hash(nets[s]), 'after_sha256': CM.sha_file(ck)}
        frozen[s]['frozen'] = frozen[s]['stageT_param_hash'] == frozen[s]['loaded_param_hash'] == frozen[s]['after_param_hash'] and \
            frozen[s]['stageT_sha256'] == frozen[s]['after_sha256']
    rep['frozen'] = frozen
    cj0 = json.loads((CM.OUT / 'stageC' / name / 'stageC.json').read_text())
    rep['historical_identity'] = {'C3': {s: {'before': cj0['c3'][str(s)], 'after': c3h[s], 'equal': cj0['c3'][str(s)] == c3h[s]} for s in c3h},
                                  'C1': {'before': cj0['c1_sha256'], 'after': c1h, 'equal': cj0['c1_sha256'] == c1h}}
    maps0 = torch.load(CM.OUT / 'stageC' / name / 'maps_C.pt')
    f3 = S.scale_factor(3.125)
    pool = lambda m: S.flat_pool(m[:S.NFAM].sum(0).double(), f3).sum(-1)
    rep['changed'] = {}
    for c in ('FIX', 'BOUNCE'):
        ref1 = store[c]['B0']['maps']; ref0 = maps0[f'{c}:B0']['maps']
        r1 = pool(ref1.mean(0)); r0 = pool(ref0.mean(0))
        c1m, _ = E8.core_mask(r1[:, None]); c0m, _ = E8.core_mask(r0[:, None])
        chg = c0m | c1m
        err = lambda est: float((pool(est) - r1).abs()[chg].sum() / r1[chg].sum())
        rc = {'cells': int(chg.sum()), 'signal_change_rel': float((r1 - r0).abs()[chg].sum() / r1[chg].sum()),
              'oracle_noise': float(pool(ref1[0] - ref1[1]).abs()[chg].sum() / 2 / r1[chg].sum()), 'stale_B0': err(ref0.mean(0)), 'arms': {}}
        for a in arms:
            if a == 'B0':
                continue
            rc['arms'][a] = {'changed_region_relL1': err(store[c][a]['maps'].mean(0)),
                             'stale_changed_region_relL1': err(maps0[f'{c}:{a}']['maps'].mean(0)) if f'{c}:{a}' in maps0 else None,
                             'bias_3.125': rep['E'][c]['metrics'][a]['bias_3.125'], 'flux_rel': rep['E'][c]['metrics'][a]['flux_rel']}
        rep['changed'][c] = rc
    cj = json.loads((CM.OUT / 'stageC' / name / 'stageC.json').read_text())
    g_ = pe['gate']
    G = {}
    for s in pr['stageT']['seeds']:
        a = f'C2_s{s}'
        G[s] = {'frozen': frozen[s]['frozen']}
        for c in ('FIX', 'BOUNCE'):
            rc = rep['changed'][c]
            G[s][f'{c}_reuse_vs_stale'] = rc['arms'][a]['changed_region_relL1'] <= g_['reuse_vs_stale_ratio'] * rc['stale_B0']
            G[s][f'{c}_t1_quality'] = rc['arms'][a]['bias_3.125'] <= g_['t1_bias_factor'] * max(cj['C'][c]['metrics'][a]['bias_3.125'], g_['t1_bias_floor'])
    G['domain_identity'] = rep['domain_identity_unchanged']
    G['in_room'] = rep['in_room']
    G['pass'] = G['domain_identity'] and G['in_room'] and all(all(v.values()) for v in G.values() if isinstance(v, dict))
    rep['G_E'] = G
    out_maps = {f'{c}:{a}': {'maps': store[c][a]['maps']} for c in store for a in arms}
    out_maps.update({f'stale:{c}:{a}': {'maps': maps0[f'{c}:{a}']['maps']} for c in ('FIX', 'BOUNCE') for a in arms if f'{c}:{a}' in maps0})
    torch.save(out_maps, out / 'maps_E.pt')
    rep['peak_gpu_bytes_stage'] = torch.cuda.max_memory_allocated()
    CM.jd(rep, out / 'stageE.json')
    log(tag, 'G_E', G)
    return G['pass']


if __name__ == '__main__':
    pr = CM.protocol()
    st = sys.argv[1]
    if st == 'A':
        ok = stage_a(pr)
    elif st == 'B':
        ok = stage_b(pr, sys.argv[2])
    elif st == 'R':                 # resource micro-benchmarks, run alone after every other stage (uncontended)
        o = CM.OUT / 'stageR'
        r = {'env': CM.env(), 'bench': bench(pr, o)}
        CM.jd(r, o / 'stageR.json')
        ok = True
    elif st == 'T':
        ok = stage_t(pr)
    elif st == 'C':
        ok = stage_c(pr, sys.argv[2])
    elif st == 'D':
        ok = stage_d(pr, sys.argv[2])
    elif st == 'E':
        ok = stage_e(pr, sys.argv[2])
    elif st == 'DE':
        ok = stage_d(pr, sys.argv[2], 'moved')
    else:
        raise SystemExit(f'unknown stage {st}')
    sys.stdout.flush(); sys.stderr.flush()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    os._exit(0 if ok else 3)
