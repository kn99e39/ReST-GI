"""WL118J analysis: mean, bias z, variance, max single-sample share and cost per slot and arm (rules fixed before the main run).

Scalar per sample = R + G + B. Replica = 512 proposals, estimate = sum / accepted (as the archived table).
SE of a run mean: batch means over 64 equal groups of replicas (robust to the per-sample variance estimate under heavy tails).
Expectation check (per slot, pair MIS vs nee and MIS vs bsdf): |z| <= 3 -> CONSISTENT, else INCONSISTENT; a comparison whose
either arm has a whole-run maximum single-sample share > 1 % is UNRESOLVED (its mean is not converged enough to test).
Heavy-tail reduction on the peak slot: per-sample variance ratio nee / MIS at equal samples and at equal time
(var x seconds per sample), and the 512-spp replica maximum single-sample share (median, p99, max).
"""
import json
import sys
from pathlib import Path

import numpy as np

ARMS = ('nee', 'bal', 'pow', 'bsdf', 'neeH')
FILES = dict(nee='m_nee.npz', bal='m_bal.npz', pow='m_pow.npz', bsdf='m_bsdf.npz', neeH='heavy_nee.npz')   # neeH: independent 4x nee run
G = 64


POOL = []      # extra result directories pooled into the same arm (independent extension streams)


def load(d, arm):
    z = np.load(d / FILES[arm])
    m = {k: z[k] for k in z.files}
    for e in POOL:
        if (e / FILES[arm]).exists():
            x = np.load(e / FILES[arm])
            assert np.array_equal(x['slots'], m['slots']) and int(x['B']) == int(m['B'])
            for k in ('sum', 'f2', 'cnt', 'mx', 'mxf2', 'top'):
                m[k] = np.concatenate([m[k], x[k]], 1)
            for k in ('seconds', 'kernel_seconds'):
                m[k] = np.concatenate([m[k], x[k][1:]])
    return m


def slot_stats(m, s, sec_per_sample):
    S = m['sum'][s].sum(-1)          # (nr,) replica scalar sums
    F = m['f2'][s].sum(-1)
    C = m['cnt'][s].astype(np.float64)
    mx = m['mx'][s]
    n = C.sum()
    mean = S.sum() / n
    nr = len(S)
    g = nr // G
    bm = S[:g * G].reshape(G, g).sum(1) / C[:g * G].reshape(G, g).sum(1)
    se = bm.std(ddof=1) / np.sqrt(G)
    # per-sample variance from replica sums is not available; use the replica-level estimate (512-proposal replicas)
    rep_est = S / np.maximum(C, 1)
    share = np.where(S > 0, mx / np.maximum(S, 1e-300), 0.0)
    top = float(m['top'][s].max())
    return dict(samples=int(n), mean=float(mean), f2_mean=float(F.sum() / n), se=float(se), rel_se=float(se / max(mean, 1e-300)),
                replica_var=float(rep_est.var(ddof=1)), replica_sd_rel=float(rep_est.std(ddof=1) / max(mean, 1e-300)),
                var_per_sample_equiv=float(se ** 2 * n), run_max_share=float(top / max(S.sum(), 1e-300)),
                replica_maxshare_median=float(np.median(share)), replica_maxshare_p99=float(np.quantile(share, .99)),
                replica_maxshare_max=float(share.max()), replica_frac_share_gt_half=float((share > .5).mean()),
                replica_est_max_over_mean=float(rep_est.max() / max(mean, 1e-300)),
                sec_per_sample=sec_per_sample)


def main(d, *pool):
    d = Path(d)
    POOL[:] = [Path(p) for p in pool]
    ms = {a: load(d, a) for a in ARMS if (d / FILES[a]).exists()}
    slots = [int(x) for x in next(iter(ms.values()))['slots']]
    out = dict(slots=slots, arms={}, compare={})
    for a, m in ms.items():
        sec = m['seconds'][1:] if len(m['seconds']) > 1 else m['seconds']      # first launch includes JIT compilation
        sps = float(np.median(sec) / (int(m['B']) * len(slots)))
        ks = m['kernel_seconds'][1:] if 'kernel_seconds' in m else None
        kps = float(np.median(ks) / (int(m['B']) * len(slots))) if ks is not None and len(ks) else None
        out['arms'][a] = dict(seconds_per_launch_median=float(np.median(sec)), launches=len(m['seconds']),
                              sec_per_sample=sps, kernel_sec_per_sample=kps,
                              kernel_seconds_per_launch_median=float(np.median(ks)) if kps else None,
                              slots={str(s): slot_stats(m, i, sps) for i, s in enumerate(slots)})
    for i, s in enumerate(slots):
        c = {}
        for mis in ('bal', 'pow'):
            for other in ('nee', 'neeH', 'bsdf'):
                if mis not in ms or other not in ms:
                    continue
                x, y = out['arms'][mis]['slots'][str(s)], out['arms'][other]['slots'][str(s)]
                z = (x['mean'] - y['mean']) / np.hypot(x['se'], y['se'])
                st = 'UNRESOLVED' if max(x['run_max_share'], y['run_max_share']) > .01 else ('CONSISTENT' if abs(z) <= 3 else 'INCONSISTENT')
                c[f'{mis}_vs_{other}'] = dict(z=float(z), rel_diff=float((x['mean'] - y['mean']) / max(y['mean'], 1e-300)), status=st)
            if mis in ms and 'nee' in ms:
                x, y = out['arms'][mis]['slots'][str(s)], out['arms']['nee']['slots'][str(s)]
                c[f'{mis}_var_ratio_nee_over_mis_equal_samples'] = y['var_per_sample_equiv'] / max(x['var_per_sample_equiv'], 1e-300)
                c[f'{mis}_var_ratio_nee_over_mis_equal_time'] = (y['var_per_sample_equiv'] * y['sec_per_sample']) / max(
                    x['var_per_sample_equiv'] * x['sec_per_sample'], 1e-300)
                kx, ky = out['arms'][mis]['kernel_sec_per_sample'], out['arms']['nee']['kernel_sec_per_sample']
                if kx and ky:
                    c[f'{mis}_var_ratio_nee_over_mis_equal_kernel_time'] = (y['var_per_sample_equiv'] * ky) / max(
                        x['var_per_sample_equiv'] * kx, 1e-300)
        out['compare'][str(s)] = c
    (d / ('analysis_pooled.json' if POOL else 'analysis.json')).write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out['compare'], indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
