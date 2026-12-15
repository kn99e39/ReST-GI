"""WL132 Amendment 4, V2 statistical qualification instrumentation (qualification only; no target, estimator or training change).

Recovered contract ("sidecar_ztest", pre-freeze development check of 2026-12-14 09:43 KST, results/int132/dev/sidecar_ztest_g000.json;
the code is in this session's transcript and is reproduced literally in group_z below):
  residual  d = val - f2_item[j][pid, bn] over ok sidecar samples (val = the sidecar probe's f2 contribution, f2_item = the
            authenticated WL114A item f2 cell mean, 64 spp; "f2 noise not added")
  groups    200 pseudo-random cell groups g = (pid * 7919 + bn * 31) % 200, per light j and channel c
  z         mean(d) / (std(d) / sqrt(n)) with numpy std (ddof 0), groups with std > 0
  statistic SD of the 200 x lights x 3 z values (pre-freeze g000, m = 2: n 2400, mean -0.078, SD 0.999); rule interval [0.9, 1.1]
  purpose   the pointwise sidecar targets estimate the same per-(patch, bin) f2 cell mean as the item f2 used by the OWN loss
            (no target-generation bias), with a per-sample variance that is consistent with the observed group means.

Subcommands
  ztest   (CPU)      group_z on sidecar files: --sidecars FILE... -> JSON with per-item / per-light statistics and diagnostics;
                     --bias b multiplies every sidecar value by (1 + b) before the statistic (sensitivity control only)
  native  (GPU, new stack: rest_rt117_venv)  native control under the same estimand: m independent single-sample native
          pt114a field_components runs (spp 1, b 1) per light at seeds item light seed + OFFSET + r * 1,000,000; the cells with
          count 1 are the samples (val = that run's f2 cell value, ok = count 1); the same group_z against the same item f2.
  selftat (GPU, new stack)  reproduction of the frozen lr3_132 selftest D_pointwise statistics (sidecar vs independent 16-spp
          field_components, per-slot z with the 16-sample reference variance, patch aggregation; native 2-spp null control) for
          item g000 light 0, over R replicate seed sets, and the same statistic with an oracle variance from a 256-spp pointwise
          run (diagnostic of the variance estimator).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
NB = 64
NG = 200


def group_z(pid, bn, val, ok, f2j):
    """Literal pre-freeze statistic for one light: returns z [3, 200] (nan where std == 0) and diagnostics."""
    pid = pid.astype(np.int64); bn = bn.astype(np.int64)
    okm = ok.astype(bool)
    d = (val.astype(np.float64) - f2j.astype(np.float64)[pid, bn])[okm]
    p, b = pid[okm], bn[okm]
    g = (p * 7919 + b * 31) % NG
    n = np.bincount(g, minlength=NG).astype(np.float64)
    z = np.full((3, NG), np.nan)
    var = np.zeros((3, NG)); mean = np.zeros((3, NG))
    for c in range(3):
        s1 = np.bincount(g, weights=d[:, c], minlength=NG)
        s2 = np.bincount(g, weights=d[:, c] ** 2, minlength=NG)
        m = s1 / np.maximum(n, 1)
        v = np.maximum(s2 / np.maximum(n, 1) - m ** 2, 0.0)         # numpy std ddof 0
        sd = np.sqrt(v)
        ok_ = (n > 0) & (sd > 0)
        z[c, ok_] = m[ok_] / (sd[ok_] / np.sqrt(n[ok_]))
        var[c] = v; mean[c] = m
    # diagnostics (not the rule): (a) f2-noise-aware SE: the item f2 cell mean carries ~ per-sample variance / 64 and is shared
    # by the samples of one cell -> Var(group mean of d) ~ v / n * (1 + sum_cells m_c^2 / (64 n));
    cell = p * NB + b
    mc = np.bincount(cell)
    mc = mc[mc > 0]
    infl = 1.0 + float((mc.astype(np.float64) ** 2).sum() / (64.0 * mc.sum()))
    z_aware = z / np.sqrt(infl)
    ring = {}
    for r in range(4):
        sel = (b // 16) == r
        x = d[sel]
        ring[r] = (x.mean(0) / (x.std(0) / np.sqrt(len(x)))).tolist() if len(x) > 1 else None
    return z, {'n_ok': int(okm.sum()), 'n_all': int(len(okm)), 'ok_frac': float(okm.mean()), 'samples_per_cell_mean': float(mc.mean()),
               'f2_noise_inflation_factor_var': infl, 'z_aware': z_aware, 'ring_z': ring}


def summarize(zs):
    z = np.concatenate([x[np.isfinite(x)].ravel() for x in zs]) if zs else np.zeros(0)
    if not len(z):
        return {'n': 0}
    n = len(z)
    sd = float(z.std())
    return {'n': n, 'mean': float(z.mean()), 'sd': sd, 'sd_se_normal': sd / np.sqrt(2 * (n - 1)),
            'frac_abs_gt3': float((np.abs(z) > 3).mean()), 'q': np.quantile(z, [0.001, 0.01, 0.5, 0.99, 0.999]).tolist(),
            'kurtosis_excess': float(((z - z.mean()) ** 4).mean() / max(z.var() ** 2, 1e-300) - 3)}


def item_of(sc_path, sc):
    meta = json.loads(str(sc['meta']))
    p = Path(meta['item'])
    if not p.exists():
        p = REPO / 'results' / 'ecro_lr3_114a' / 'primary' / 'data' / Path(sc_path).parent.name / (Path(sc_path).stem.split('_')[0] + '.npz')
    return p, meta


def cmd_ztest(a):
    out = {'what': 'recovered sidecar_ztest (literal pre-freeze statistic) on sidecar files', 'items': {}, 'bias_injected': a.bias}
    allz, allz_aw = [], []
    for f in a.sidecars:
        t0 = time.time()
        sc = np.load(f)
        ip, meta = item_of(f, sc)
        it = np.load(ip)
        f2 = it['f2']
        zs, zaw, per = [], [], {}
        for j in range(sc['pid'].shape[0]):
            val = sc['val'][j].astype(np.float64) * (1.0 + a.bias)    # --bias: sensitivity control only (default 0 = unchanged)
            z, dg = group_z(sc['pid'][j], sc['bn'][j], val, sc['ok'][j], f2[j])
            zs.append(z); zaw.append(dg.pop('z_aware'))
            per[j] = {'z': summarize([z]), **dg}
        out['items'][str(f)] = {'item': str(ip), 'm': meta.get('samples_per_patch_bin'), 'summary': summarize(zs),
                                'summary_f2_noise_aware_diag': summarize(zaw), 'per_light': per, 'seconds': time.time() - t0}
        allz += zs; allz_aw += zaw
        print(Path(f).name, round(out['items'][str(f)]['summary']['sd'], 4), flush=True)
    out['pooled'] = summarize(allz)
    out['pooled_f2_noise_aware_diag'] = summarize(allz_aw)
    per_item_sd = [v['summary']['sd'] for v in out['items'].values()]
    out['per_item_sd'] = {'values': per_item_sd, 'min': min(per_item_sd), 'max': max(per_item_sd), 'mean': float(np.mean(per_item_sd))}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float), encoding='utf-8')
    print('pooled', out['pooled'])


def backend():
    sys.path.insert(0, str(HERE.parent))
    import lr3_132 as L3  # noqa: E402  (frozen; env117 selects Mitsuba 3.9.1)
    return L3, L3.LR3Backend()


def cmd_native(a):
    L3, be = backend()
    out = {'what': 'native control: m single-sample native field_components runs per light, same group_z vs item f2',
           'offset': a.offset, 'm': a.m, 'items': {}}
    allz = []
    for ipath in a.items:
        t0 = time.time()
        ip = Path(ipath)
        split, i, seed_of = L3.item_light_seeds(ip)
        it = np.load(ip)
        lights = json.loads(str(it['lights']))
        zs, per = [], {}
        for j, pos in enumerate(lights):
            L = L3.P.Lights([{'pos': pos, 'rgb': [L3.INTENSITY] * 3}])
            pid_l, bn_l, val_l, ok_l = [], [], [], []
            seeds = []
            for r in range(a.m):
                sd = seed_of(j) + a.offset + r * 1_000_000
                seeds.append(sd)
                f2r, _, cnt = be.ctx.field_components(L, 1, sd, b=1)
                cell = np.arange(be.N * NB)
                c = cnt.reshape(-1)
                pid_l.append(cell // NB); bn_l.append(cell % NB); val_l.append(f2r.reshape(-1, 3)); ok_l.append(c > 0.5)
            z, dg = group_z(np.concatenate(pid_l), np.concatenate(bn_l), np.concatenate(val_l), np.concatenate(ok_l), it['f2'][j])
            dg.pop('z_aware')
            zs.append(z)
            per[j] = {'z': summarize([z]), 'seeds': seeds, **dg}
        out['items'][str(ip)] = {'summary': summarize(zs), 'per_light': per, 'seconds': time.time() - t0}
        allz += zs
        print(ip.name, round(out['items'][str(ip)]['summary']['sd'], 4), flush=True)
    out['pooled'] = summarize(allz)
    per_item_sd = [v['summary']['sd'] for v in out['items'].values()]
    out['per_item_sd'] = {'values': per_item_sd, 'min': min(per_item_sd), 'max': max(per_item_sd), 'mean': float(np.mean(per_item_sd))}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float), encoding='utf-8')
    print('pooled', out['pooled'])


def zstats_selftest(mean_a, n_a, mean_b, n_b, varr, N):
    """lr3_132 selftest zstats (lines 1661-1673), returning the per-slot z and per-patch z arrays."""
    ok = (n_a > 0) & (n_b > 0) & (varr.sum(1) > 0)
    d = (mean_a - mean_b).sum(1)[ok]
    se = np.sqrt(varr.sum(1)[ok] * (1 / n_a[ok] + 1 / n_b[ok]))
    zz = d / se
    pa = np.bincount(np.nonzero(ok)[0] // NB, weights=d, minlength=N)
    pv = np.bincount(np.nonzero(ok)[0] // NB, weights=se ** 2, minlength=N)
    zp = pa[pv > 0] / np.sqrt(pv[pv > 0])
    return zz, zp


def cmd_selfstat(a):
    L3, be = backend()
    ip = REPO / 'results' / 'ecro_lr3_114a' / 'primary' / 'data' / 'train' / 'g000.npz'
    split, i, seed_of = L3.item_light_seeds(ip)
    it = np.load(ip)
    pos = json.loads(str(it['lights']))[0]
    L = L3.P.Lights([{'pos': pos, 'rgb': [L3.INTENSITY] * 3}])
    N = be.N; ns = N * NB
    t0 = time.time()
    orc = be.probe_samples(L, a.oracle_spp, seed_of(0) + a.offset + 900_000, b=16, kmax=2, keep=False)
    var_or = np.maximum(orc['sum2'] / np.maximum(orc['cnt'], 1)[:, None] - (orc['sum'] / np.maximum(orc['cnt'], 1)[:, None]) ** 2, 0) \
        * (orc['cnt'] / np.maximum(orc['cnt'] - 1, 1))[:, None]
    reps = []
    for r in range(a.reps):
        base = seed_of(0) + a.offset + r * 10_000
        f2_fc, _, cnt_fc = be.ctx.field_components(L, 16, base + 1, b=2)
        rr = be.probe_samples(L, 16, base + 1, b=2, kmax=2, keep=False)            # pointwise twin of the reference (same seed)
        mref = rr['sum'] / np.maximum(rr['cnt'], 1)[:, None]
        var = np.maximum(rr['sum2'] / np.maximum(rr['cnt'], 1)[:, None] - mref ** 2, 0) * (rr['cnt'] / np.maximum(rr['cnt'] - 1, 1))[:, None]
        sc = be.probe_samples(L, 2, base + 2, b=2, kmax=2, keep=False)              # sidecar-style integrated samples
        msc = sc['sum'] / np.maximum(sc['cnt'], 1)[:, None]
        f2_n2, _, cnt_n2 = be.ctx.field_components(L, 2, base + 3, b=2)            # native 2-spp null control
        fref = f2_fc.reshape(ns, 3).astype(np.float64); nref = cnt_fc.reshape(-1).astype(np.float64)
        row = {}
        for arm, (ma, na) in {'sidecar': (msc, sc['cnt']), 'native_null': (f2_n2.reshape(ns, 3).astype(np.float64), cnt_n2.reshape(-1).astype(np.float64))}.items():
            for vk, vv in (('ref16', var), ('oracle', var_or)):
                zz, zp = zstats_selftest(ma, na, fref, nref, vv, N)
                row[f'{arm}|{vk}'] = {'slot_z_sd': float(zz.std()), 'patch_z_sd': float(zp.std()), 'patch_z_mean': float(zp.mean()),
                                      'patch_n': int(len(zp)), 'slot_n': int(len(zz))}
                if vk == 'ref16':
                    row[f'{arm}|ref16']['patch_z'] = zp
        # paired bootstrap over patches of the patch-z SD difference (sidecar - null), same reference
        za, zb = row['sidecar|ref16'].pop('patch_z'), row['native_null|ref16'].pop('patch_z')
        k = min(len(za), len(zb))
        rng = np.random.default_rng(13299 + r)
        bs = []
        for _ in range(500):
            ix = rng.integers(0, k, k)
            bs.append(za[ix].std() - zb[ix].std())
        row['patch_z_sd_diff_sidecar_minus_null'] = {'value': float(za[:k].std() - zb[:k].std()), 'boot_se': float(np.std(bs)),
                                                      'note': 'patch arrays aligned only when both arms keep the same patches'}
        row['seeds_base'] = base
        reps.append(row)
        print('rep', r, {k_: (v_['patch_z_sd'] if isinstance(v_, dict) and 'patch_z_sd' in v_ else None) for k_, v_ in row.items()}, flush=True)
    out = {'what': 'frozen selftest D_pointwise patch-z statistic: replicate seed sets and an oracle-variance variant (diagnostic)',
           'item': str(ip), 'light': 0, 'oracle_spp': a.oracle_spp, 'reps': reps, 'seconds': time.time() - t0,
           'frozen_record': {'sidecar_patch_z_sd': 2.127479660175023, 'null_patch_z_sd': 1.8803}}
    for key in ('sidecar|ref16', 'native_null|ref16', 'sidecar|oracle', 'native_null|oracle'):
        vals = [r_[key]['patch_z_sd'] for r_ in reps]
        out[f'summary_{key}'] = {'mean': float(np.mean(vals)), 'sd_over_reps': float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                                 'values': vals}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    z = sp.add_parser('ztest'); z.add_argument('--sidecars', nargs='+', required=True); z.add_argument('--out', required=True)
    z.add_argument('--bias', type=float, default=0.0)
    n = sp.add_parser('native'); n.add_argument('--items', nargs='+', required=True); n.add_argument('--out', required=True)
    n.add_argument('--m', type=int, default=4); n.add_argument('--offset', type=int, default=9_000_000)
    s = sp.add_parser('selfstat'); s.add_argument('--out', required=True); s.add_argument('--reps', type=int, default=4)
    s.add_argument('--oracle-spp', type=int, default=256); s.add_argument('--offset', type=int, default=20_000_000)
    a = ap.parse_args()
    {'ztest': cmd_ztest, 'native': cmd_native, 'selfstat': cmd_selfstat}[a.cmd](a)


if __name__ == '__main__':
    main()
