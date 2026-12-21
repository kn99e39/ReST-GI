"""WL118L stratified attribution of one arm's target statistics to patch-level scene structure (validation halves; no model).

Per item, per patch n, sums over (light, bin, channel) of the moments that define the OWN-optimal scale of p = h0 against t = h1
(den from h1, g = 0.5, exactly as stats118l / train118c.scale_stats):
  AA, BB, AB, AT, BT, AT2, BTH   with A = a0 / den, B = b0 / den, Tt = (a1 + b1) / den, T2 = a1 / den, TH = b1 / den
  loss_half = sum ((a0 + b0 - t) / den)^2, loss_zero = sum (t / den)^2 (whole OWN term), energy = sum of the half mean
For a patch set S: gamma*(S) = (AT + BT + AT2 + BTH) / (2 AA + 2 BB + 2 AB) summed over S (the per-cell mean cancels).

Strata (one partition per attribute; every patch is in exactly one class of each partition):
  material   glossy (RoughPlastic / RoughConductor with alpha <= 0.1), rough (alpha > 0.1), diffuse, dielectric, emitter
  albedo     dark (max channel < 0.1), mid (< 0.5), bright (>= 0.5), none (dielectrics); albedo = diffuse_reflectance /
             reflectance / specular_reflectance
  area       sliver (< 0.01 cell^2), small (< 0.1 cell^2), regular
  planarity  curved (mesh102 PCOS < 0.9), planar
  side       front, back
  group      BMW27: the WL118B prep118b object groups; LR3: object id without the _000N suffix
Per class: patches, area share, energy share, OWN loss share at p = h0 and at p = 0, gamma* within the class and gamma* of the
rest of the scene (class left out); medians over items and pooled over items.

    python strat118l.py <arm> <arm_root> <out.json>
"""
import json, re, sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_lr3_114c'))
from loss114c import own_den  # noqa: E402

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
G = 0.5
MOM = ('AA', 'BB', 'AB', 'AT', 'BT', 'AT2', 'BTH', 'loss_half', 'loss_zero', 'energy')
BMW_GROUPS = {'paint': ('carShell__',), 'floor': ('Floor__',), 'tyres': ('TireRubber__', 'TireRim__'), 'interior': ('Interior__', 'Platform__'),
              'glass': ('Window__', 'lightsGlass__', 'lightsInterior2__', 'lightsLid__'), 'light': ('Light__',)}


@torch.no_grad()
def item_moments(z):
    g = lambda k: torch.as_tensor(z[k], device=DEV).double()
    a0, b0, a1, b1 = g('f2'), g('fhF'), g('f2b'), g('fhFb')
    den = own_den(a1 + b1, G)
    A, B, Tt, T2, TH = a0 / den, b0 / den, (a1 + b1) / den, a1 / den, b1 / den
    ps = lambda x: x.sum((0, 2, 3)).cpu().numpy()                    # [L, N, 64, 3] -> [N]
    return {'AA': ps(A * A), 'BB': ps(B * B), 'AB': ps(A * B), 'AT': ps(A * Tt), 'BT': ps(B * Tt), 'AT2': ps(A * T2), 'BTH': ps(B * TH),
            'loss_half': ps((A + B - Tt) ** 2), 'loss_zero': ps(Tt ** 2), 'energy': ps(.5 * (a0 + b0 + a1 + b1))}


def gam(m, sel):
    num = m['AT'][sel].sum() + m['BT'][sel].sum() + m['AT2'][sel].sum() + m['BTH'][sel].sum()
    den = 2 * (m['AA'][sel].sum() + m['BB'][sel].sum() + m['AB'][sel].sum())
    return float(num / den) if den > 0 else float('nan')


def classes(attrs, objs, scene):
    pobj, pcos, parea, pside = attrs['pobj'], attrs['pcos'], attrs['parea'], attrs['pside']
    cell2 = objs['cell'] ** 2
    ob = objs['objects']

    def mat(o):
        if o['emitter']:
            return 'emitter'
        b = o['bsdf']
        if 'Dielectric' in b:
            return 'dielectric'
        if b in ('RoughPlastic', 'RoughConductor'):
            return 'glossy' if (o['alpha'] is not None and o['alpha'] <= 0.1) else 'rough'
        return 'diffuse'

    def alb(o):
        if not o['albedo']:
            return 'none'
        a = max(o['albedo'])
        return 'dark' if a < 0.1 else ('mid' if a < 0.5 else 'bright')

    def grp(o):
        sid = o['id']
        if scene == 'bmw':
            return next((k for k, pre in BMW_GROUPS.items() if sid.startswith(pre)), 'other')
        return re.sub(r'_\d+$', '', sid)

    per_obj = {k: np.array([f(o) for o in ob]) for k, f in (('material', mat), ('albedo', alb), ('group', grp))}
    out = {k: v[pobj] for k, v in per_obj.items()}
    out['area'] = np.where(parea < 0.01 * cell2, 'sliver', np.where(parea < 0.1 * cell2, 'small', 'regular'))
    out['planarity'] = np.where(pcos < 0.9, 'curved', 'planar')
    out['side'] = np.where(pside < 0, 'back', 'front')
    return out


def main(arm, root, out):
    root = Path(root)
    attrs = dict(np.load(root / 'patch_attrs.npz'))
    objs = json.loads((root / 'patch_attrs.json').read_text())
    scene = 'bmw' if arm.startswith('B') else 'lr3'
    files = sorted((root / 'val').glob('g[0-9][0-9][0-9].npz'))
    assert files, 'no validation items'
    mom = [item_moments(np.load(f)) for f in files]
    pooled = {k: sum(m[k] for m in mom) for k in MOM}
    N = len(attrs['pobj'])
    cl = classes(attrs, objs, scene)
    area = attrs['parea']
    res = {'arm': arm, 'items': len(files), 'N': N, 'gamma_star_all_median': float(np.median([gam(m, slice(None)) for m in mom])),
           'gamma_star_all_pooled': gam(pooled, slice(None)), 'partitions': {}}
    for part, lab in cl.items():
        rows = {}
        for c in sorted(set(lab.tolist())):
            s, r_ = lab == c, lab != c
            rows[c] = {'patches': int(s.sum()), 'area_share': float(area[s].sum() / area.sum()),
                       'energy_share': float(pooled['energy'][s].sum() / pooled['energy'].sum()),
                       'loss_half_share': float(pooled['loss_half'][s].sum() / pooled['loss_half'].sum()),
                       'loss_zero_share': float(pooled['loss_zero'][s].sum() / pooled['loss_zero'].sum()),
                       'gamma_within_median': float(np.nanmedian([gam(m, s) for m in mom])), 'gamma_within_pooled': gam(pooled, s),
                       'gamma_without_median': float(np.nanmedian([gam(m, r_) for m in mom])) if r_.any() else float('nan'),
                       'gamma_without_pooled': gam(pooled, r_) if r_.any() else float('nan')}
        res['partitions'][part] = rows
    lh = pooled['loss_half']; k = max(1, N // 100)
    top = np.argsort(-lh)[:k]
    res['top1pct_loss_patches'] = {'loss_half_share': float(lh[top].sum() / lh.sum()),
                                   'composition': {p: {c: int((cl[p][top] == c).sum()) for c in sorted(set(cl[p][top].tolist()))} for p in cl}}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({'arm': arm, 'gamma_all': res['gamma_star_all_median'],
                      'material': {c: (round(v['loss_half_share'], 3), round(v['gamma_without_median'], 4)) for c, v in res['partitions']['material'].items()}}), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:4])
