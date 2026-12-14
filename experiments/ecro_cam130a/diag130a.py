"""WL130A post hoc diagnostic (after the primary run; reads no primary result, changes nothing): exit-ray classification of the camera-side
excursion, torch ownership (first_hit_ml) vs the Dr.Jit native continuation (walk_pt86 first hit), per exit tag, on one view.
usage: python diag130a.py <scene> [view] [res] [spp]  -> results/cam130a/diag/exitclass_<scene>_<view>.json
"""
import json, sys
import numpy as np
import torch

import camopt130a as CA
import scene130a as SC
import stage130a as STA
import walk130a as W
from stage130a import TD

name = sys.argv[1]; cam = sys.argv[2] if len(sys.argv) > 2 else 'V0'
res = int(sys.argv[3]) if len(sys.argv) > 3 else 128; spp = int(sys.argv[4]) if len(sys.argv) > 4 else 4
pr = STA.protocol()
sc = STA.scenes(pr)[name]; SC.activate(sc)
pl = sc.pl
ctx = TD.Ctx(sc.cfg(), cam, res)
nets, _ = STA.frozen_nets(pr, pl.dom.alpha > 0)
arms = {'B2': STA.arms_for(sc, nets)['B2']}
g = torch.Generator(device=CA.DEV); g.manual_seed(12345)
conf = np.zeros((4, 4, 4), np.int64)      # tag x torch cls(+1) x drjit cls(+1)
dis = {'cos_exit_normal': [], 'height_y': [], 'tag': [], 'torch': [], 'drjit': []}
for o, d, pix in CA.cam_chunks(cam, res, spp, g, 16):
    cls, *_ = SC.first_hit_ml(pl, None, o, d)
    dm = cls == 0
    if not bool(dm.any()):
        continue
    ol = pl.rigid.to_local_p(o[dm]); dl = pl.rigid.to_local_d(d[dm])
    ex, _, _ = CA.smooth_chain(pl, arms, ol, dl) if pl.dom.alpha == 0 else CA.rough_excursion(pl, arms['B2'], 'B2', ol, dl, g)
    P, w, tag, sid, plen, thr = ex.cat()
    if P.shape[0] == 0:
        continue
    ow = pl.rigid.to_world_p(P); ww = pl.rigid.to_world_d(w)
    ct, *_ = SC.first_hit_ml(pl, None, ow + 1e-7 * ww, ww)
    _, cd = W.walk_pt86(ctx.scene, ctx.obj, (ow + 1e-4 * ww).float().cpu().numpy(), ww.float().cpu().numpy(), 7, depth=1)
    ct = ct.cpu().numpy().astype(int); tg = tag.cpu().numpy().astype(int)
    np.add.at(conf, (tg, ct + 1, cd + 1), 1)
    bad = ct != cd
    if bad.any():
        dis['height_y'] += ow[torch.as_tensor(bad, device=ow.device)][:, 1].cpu().numpy()[:2000].tolist()
        dis['tag'] += tg[bad][:2000].tolist(); dis['torch'] += ct[bad][:2000].tolist(); dis['drjit'] += cd[bad][:2000].tolist()
        dis['cos_exit_normal'] += ww[torch.as_tensor(bad, device=ww.device)][:, 1].cpu().numpy()[:2000].tolist()   # world y of the exit direction
lab = ['miss', 'domain', 'room', 'emitter']
out = {'scene': name, 'view': cam, 'res': res, 'spp': spp, 'note': 'post hoc diagnostic; classes: -1 miss, 0 optical domain, 1 room, 2 emitter',
       'confusion_by_tag': {t: {f'torch {lab[i]}': {f'drjit {lab[j]}': int(conf[ti, i, j]) for j in range(4) if conf[ti, i, j]} for i in range(4) if conf[ti, i].sum()}
                            for ti, t in enumerate(('R', 'T0', 'T1', 'T2p'))},
       'agreement': float(np.trace(conf.sum(0)) / max(conf.sum(), 1)),
       'disagreeing_sample': {k: (np.percentile(v, [0, 5, 50, 95, 100]).tolist() if k in ('height_y', 'cos_exit_normal') and v else
                                  {str(x): int(c) for x, c in zip(*np.unique(v, return_counts=True))} if v else None) for k, v in dis.items()}}
od = STA.OUT / 'diag'; od.mkdir(parents=True, exist_ok=True)
(od / f'exitclass_{name}_{cam}.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
print(json.dumps(out, indent=1))
