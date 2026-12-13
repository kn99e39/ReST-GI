"""WL129 Module H: tessellation robustness (C3) of B1 and A1.

For every tessellation family (plane, material boundary, piecewise-planar fold) and member (level x pattern), the family surface is
placed in the standard room with a block 2 cm below it and the ceiling light; B1 and A1 are built at the B1 count of that member.
Physical correspondence: M area-uniform points of the physical family surface (drawn on the reference member, level 1 regular) are
located on each member's partition (A1: full tree traversal on position and facet normal; B1: the B0 key), and the label maps are
compared with the reference member's: area-weighted mean over reference patches of the best-match IoU.

  python moduleH129.py OUT
"""
import json
import sys
from pathlib import Path

import numpy as np

import carrier129 as C
import common129 as CM
import ctx129 as X
import fixtures129 as FX
import scenes129 as SC

mi = X.mi
HERE = Path(__file__).resolve().parent
PROTO = json.loads((HERE / 'protocol' / 'apf129.json').read_text())
OFF = np.array([-0.65, 0.8, -0.45])
LIGHT = ((0.0, 2.59, 0.0), 0.4, (0, -1, 0), 12.0)


def build(kind, level, pattern, work):
    parts = SC.room()
    fam = FX.tess_family(kind, level, pattern)
    cols = [(0.6, 0.6, 0.6), (0.3, 0.5, 0.7)]
    for k, o in enumerate(fam):
        b = SC.bsdf('diffuse', cols[k % 2])
        parts.append((o.sid, (o.V + OFF, o.F), SC.two(b) if o.two else b))
    parts.append(('blk', FX.box((0.0, 0.66, 0.0), (0.12, 0.12, 0.12)), SC.bsdf('diffuse', (0.7, 0.5, 0.3))))
    d = SC.scene_dict(parts, Path(work) / f'{kind}_L{level}_{pattern}', light=LIGHT)
    sc = mi.load_dict(d, optimize=False)
    objs = C.objects_from_scene(sc, mi)
    names = [o.sid for o in objs]
    fam_ids = [names.index(o.sid) for o in fam]
    return sc, objs, fam_ids


def a1_locate(a1, oid, x, nrm):
    """Full traversal from the object root (no triangle fast path): leaf group of (x, facet normal) in the object frame."""
    node = a1.ROOT[oid].copy()
    for _ in range(a1.MAXDEPTH + 1):
        t = a1.NODE_TYPE[node]
        inner = t > 0
        if not inner.any():
            break
        val = np.where(t == 1, np.einsum('ij,ij->i', x, a1.NODE_A[node]), np.einsum('ij,ij->i', nrm, a1.NODE_A[node]))
        nxt = np.where(val >= a1.NODE_B[node], a1.NODE_R[node], a1.NODE_L[node])
        node = np.where(inner, nxt, node)
    return a1.tab.G2P[a1.NODE_G[node], 0]


def sample_family(objs, fam_ids, M, seed):
    """Area-uniform points on the family surface of the reference member: (object rank in family, point, facet normal)."""
    rng = np.random.default_rng(seed)
    ar = np.array([C.face_normals(objs[k].V, objs[k].F)[1].sum() for k in fam_ids])
    cnt = rng.multinomial(M, ar / ar.sum())
    R, Xs, Ns = [], [], []
    for r, (k, m) in enumerate(zip(fam_ids, cnt)):
        o = objs[k]
        fn, a = C.face_normals(o.V, o.F)
        ti = np.minimum(np.searchsorted(np.cumsum(a), rng.random(m) * a.sum(), side='right'), len(a) - 1)
        r1, r2 = rng.random(m), rng.random(m); s1 = np.sqrt(r1)
        b0, b1 = 1 - s1, s1 * (1 - r2)
        Xs.append(b0[:, None] * o.V[o.F[ti, 0]] + b1[:, None] * o.V[o.F[ti, 1]] + (1 - b0 - b1)[:, None] * o.V[o.F[ti, 2]])
        Ns.append(fn[ti]); R.append(np.full(m, r))
    return np.concatenate(R), np.concatenate(Xs), np.concatenate(Ns)


def labels(car, kind, objs, fam_ids, rank, x, n):
    oid = np.asarray(fam_ids)[rank]
    if kind == 'A1':
        return a1_locate(car, oid, x, n)
    # B1: a triangle of the member with the same facet normal gives the B0 face class
    tri = np.zeros(len(x), np.int64)
    for r, k in enumerate(fam_ids):
        fn, _ = C.face_normals(objs[k].V, objs[k].F)
        m = rank == r
        d = np.abs(n[m][:, None, :] - fn[None, :, :]).max(2) if len(fn) < 4096 else None
        if d is None:
            un, inv = np.unique(np.round(n[m], 9), axis=0, return_inverse=True)
            pick = [int(np.argmin(np.abs(fn - u).max(1))) for u in un]
            tri[m] = np.asarray(pick)[np.asarray(inv).reshape(-1)]
        else:
            tri[m] = np.argmin(d, 1)
    return car.lookup_np(objs, oid, tri, x, np.ones(len(x), bool))


def iou(ref, mem):
    pairs, cnt = np.unique(np.stack([ref, mem], 1), axis=0, return_counts=True)
    nr = dict(zip(*np.unique(ref, return_counts=True))); nm = dict(zip(*np.unique(mem, return_counts=True)))
    best = {}
    for (i, j), c in zip(pairs, cnt):
        v = c / (nr[i] + nm[j] - c)
        if v > best.get(i, 0):
            best[i] = v
    w = np.array([nr[i] for i in best]); v = np.array([best[i] for i in best])
    return float((w * v).sum() / w.sum())


def run(out, smoke=False):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    ph = dict(PROTO['moduleH'])
    if smoke:                                   # pipeline smoke only (not evidence)
        ph.update(levels=[1], patterns=['regular', 'jitter'], points=50000)   # level 1 only: identical tessellations, no C3 information
    cfg = C.A1Config(**PROTO['A1']['config'])
    rep = {}
    for kind in ph['kinds']:
        sc, objs, fam = build(kind, 1, 'regular', out / 'scenes')
        rank, x, n = sample_family(objs, fam, ph['points'], ph['seed'])
        ref = {}
        rows = []
        for level in ph['levels']:
            for pattern in ph['patterns']:
                sc, objs, fam = build(kind, level, pattern, out / 'scenes')
                b1 = C.B1(objs)
                a1 = C.A1(objs, b1.tab.N, lambda so, sx, sn: X.coupling_length(sc, so, sx, sn, objs, cfg), cfg)
                row = dict(level=level, pattern=pattern, tris=int(sum(len(objs[k].F) for k in fam)), N=int(b1.tab.N))
                for arm, car in (('B1', b1), ('A1', a1)):
                    lab = labels(car, arm, objs, fam, rank, x, n)
                    row[f'{arm}_family_patches'] = int(np.isin(car.tab.POBJ, fam).sum())
                    row[f'{arm}_unlocated'] = int((lab < 0).sum())
                    if level == 1 and pattern == 'regular':
                        ref[arm] = lab
                    row[f'{arm}_iou'] = iou(ref[arm], lab)
                rows.append(row)
                CM.log(kind, json.dumps(row))
        rep[kind] = rows
        CM.save_json(out / 'H.json', rep)
    return rep


if __name__ == '__main__':
    run(sys.argv[1], '--smoke' in sys.argv)
