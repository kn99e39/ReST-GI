"""WL129 allocation and relation statistics (numpy / scipy; carrier-independent: reads the common Tables fields)."""
import numpy as np

QS = (0.0, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0)


def q(x, qs=QS):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return {}
    return {f'p{int(round(p * 100)):02d}': float(np.quantile(x, p)) for p in qs}


def piece_second_moment(V0, E1, E2, A):
    """Integral of |x|^2 over each triangle piece."""
    p0, p1, p2 = V0, V0 + E1, V0 + E2
    s = p0 + p1 + p2
    tr = (p0 * p0).sum(1) + (p1 * p1).sum(1) + (p2 * p2).sum(1) + (s * s).sum(1)
    return A / 12.0 * tr


def patch_geometry(tab):
    """Per patch: rms radius (exact), max vertex radius, max normal deviation (deg, piece normals vs patch normal)."""
    pid = tab.T_PID
    A = tab.T_A
    M2 = np.bincount(pid, weights=piece_second_moment(tab.T_V0, tab.T_E1, tab.T_E2, A), minlength=tab.N)
    rms = np.sqrt(np.maximum(M2 / tab.PAREA - (tab.PC * tab.PC).sum(1), 0.0))
    rmax = np.zeros(tab.N)
    for P in (tab.T_V0, tab.T_V0 + tab.T_E1, tab.T_V0 + tab.T_E2):
        np.maximum.at(rmax, pid, np.linalg.norm(P - tab.PC[pid], axis=1))
    n = np.cross(tab.T_E1, tab.T_E2)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    side = tab.PSIDE[pid]
    c = np.clip(np.einsum('ij,ij->i', side[:, None] * n, tab.PN[pid]), -1, 1)
    dev = np.zeros(tab.N)
    np.maximum.at(dev, pid, np.degrees(np.arccos(c)))
    return rms, rmax, dev


def components(tab, tol=1e-6):
    """Approximate connected components per patch: pieces joined when they share a vertex position (rounded to tol)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(tab.T_V0)
    verts = np.concatenate([tab.T_V0, tab.T_V0 + tab.T_E1, tab.T_V0 + tab.T_E2])
    pid = np.tile(tab.T_PID, 3)
    key = np.concatenate([np.round(verts / tol).astype(np.int64), pid[:, None]], 1)
    _, kid = np.unique(key, axis=0, return_inverse=True)
    kid = np.asarray(kid).reshape(-1)
    nk = int(kid.max()) + 1
    rows = np.tile(np.arange(n), 3); cols = n + kid
    G = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n + nk, n + nk))
    _, lab = connected_components(G, directed=False)
    pl = np.unique(np.stack([tab.T_PID, lab[:n]], 1), axis=0)
    ncomp = np.bincount(pl[:, 0], minlength=tab.N)
    return ncomp


def alloc_stats(objs, tab, rays_per_patch=512, nb=64):
    rms, rmax, dev = patch_geometry(tab)
    ncomp = components(tab)
    A = tab.PAREA
    out = {
        'N': int(tab.N), 'N_back': int((tab.PSIDE < 0).sum()), 'total_area_m2': float(A.sum()),
        'patch_area_m2': q(A), 'rms_radius_m': q(rms), 'max_radius_m': q(rmax),
        'mean_cos_to_patch_normal': q(tab.PCOS), 'max_normal_dev_deg': q(dev),
        'small_patches': {'lt_1cm2': int((A < 1e-4).sum()), 'lt_10cm2': int((A < 1e-3).sum()),
                          'lt_1pct_median': int((A < 0.01 * np.median(A)).sum()),
                          'area_share_lt_10cm2': float(A[A < 1e-3].sum() / A.sum())},
        'components_per_patch': {'mean': float(ncomp.mean()), 'frac_gt1': float((ncomp > 1).mean()),
                                 'area_share_gt1': float(A[ncomp > 1].sum() / A.sum()), 'max': int(ncomp.max())},
        'rays_per_m2': q(rays_per_patch / A), 'state_floats_per_m2': q(nb * 3 / A),
        'normal_dev_gt45deg_frac': float((dev > 45).mean()),
    }
    per_obj = []
    for k, o in enumerate(objs):
        m = tab.POBJ == k
        per_obj.append(dict(id=o.sid, tris=int(len(o.F)), sides=len(o.sides), patches=int(m.sum()), area=float(A[m].sum()),
                            median_patch_area=float(np.median(A[m])) if m.any() else None))
    out['per_object'] = per_obj
    return out, dict(rms=rms, rmax=rmax, dev=dev, ncomp=ncomp)


def relation_stats(tab, hit, seg, K=512):
    hit = np.asarray(hit).reshape(tab.N, K).astype(np.int64)
    o = seg[:, :3].reshape(tab.N, K, 3); e = seg[:, 3:].reshape(tab.N, K, 3)
    t = np.linalg.norm(e - o, axis=2)
    miss = t >= 29.999
    nopatch = (hit < 0) & ~miss
    self_ = hit == np.arange(tab.N)[:, None]
    distinct = np.array([len(np.unique(h[h >= 0])) for h in hit])
    return {
        'rays': int(hit.size), 'miss_frac': float(miss.mean()), 'hit_without_patch_frac': float(nopatch.mean()),
        'self_hit_frac': float(self_.mean()), 'hit_dist_m': q(t[~miss]), 'short_hit_lt_1mm_frac': float(((t < 1e-3) & ~miss).mean()),
        'distinct_targets_per_patch': q(distinct), 'patches_all_miss': int(miss.all(1).sum()),
    }
