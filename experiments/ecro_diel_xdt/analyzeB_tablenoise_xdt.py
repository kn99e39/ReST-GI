"""XDT Stage B post hoc (labelled; offline, stored tables only, no GPU, no new estimator): is the object-ROI readout error that grows
from the coarse to the refined table an angular-information limit, or table Monte Carlo noise?

Facts used:
  * Under R1 the camera's event-2 vertex for an object-ROI pixel of fixtures B / C is the FLOOR seen through (or reflected by) the
    convex sphere (a ray leaving a convex sphere cannot hit it again); miss_fraction_at_x2 = 0 in stageB_metrics.json.
  * The floor is Lambertian (diffuse 0.5), so the exact table value B[p, b] of a floor patch is the same in every bin b: the 64 bins
    of one floor patch are 64 independent estimates of one number. Their scatter is the table's per-cell Monte Carlo noise, and their
    mean is an isotropic, 64x lower-noise table B_iso[p].
Method: deterministic pixel-centre rays (numpy, analytic sphere; transmitted refraction path for object pixels, i.e. the dominant
(1 - F)^2 branch) give the (floor patch, bin) each object pixel reads; the table-noise-only readout
error per pixel is B[p, b] - B_iso[p]; it is aggregated with the same 8 x 8 blocks / ROI / relative RMSE definition as analyzeB_xdt.py
(denominator: the true REACH HIGH block mean from the stored readouts). Throughput is taken as constant within a ROI (approximation).
Scope: OBJECT ROI only. For a receiver (floor) pixel the event-2 vertex is the vertex hit by a randomly BSDF-sampled ray from the floor
(mostly the sphere, i.e. the glass-surface table), averaged over many directions per pixel, so a deterministic pixel-centre mapping
does not apply there (a first version of this script included it and was wrong; removed before any use).
  python analyzeB_tablenoise_xdt.py RESULTS_ROOT
"""
import json, math, sys
from pathlib import Path
import numpy as np

R = Path(sys.argv[1]); Bd = R / 'B'; A = R / 'A'
CAM = {'B': ([0.0, 1.0, 1.7], [0.0, 0.25, 0.0]), 'C': ([1.2, 1.1, 1.2], [0.0, 0.0, 0.0])}
LEVELS = {'coarse': (0.25, 3, 4), 'fine': (0.0625, 12, 16)}
C0 = np.array([0.0, 0.40, 0.0]); RAD = 0.25; ETA = 1.5; RES = 256


def cam_rays(fix, flip):
    o = np.array(CAM[fix][0]); t = np.array(CAM[fix][1]); up = np.array([0, 1.0, 0])
    d = (t - o) / np.linalg.norm(t - o); left = np.cross(up, d); left /= np.linalg.norm(left); nu = np.cross(d, left)
    s = math.tan(math.radians(20.0))
    u = (np.arange(RES) + 0.5) / RES
    X, Y = np.meshgrid(u, u)                                # X: column, Y: row (row 0 = top)
    lx = (1 - 2 * X) * s if not flip else (2 * X - 1) * s
    ly = (1 - 2 * Y) * s
    w = lx[..., None] * left + ly[..., None] * nu + d
    return np.broadcast_to(o, w.shape).copy(), w / np.linalg.norm(w, axis=-1, keepdims=True)


def hit_sphere(o, w):
    oc = o - C0; b = (oc * w).sum(-1); c = (oc * oc).sum(-1) - RAD ** 2; disc = b * b - c
    t = -b - np.sqrt(np.maximum(disc, 0)); return np.where((disc > 0) & (t > 1e-6), t, np.inf)


def refract(w, n, eta):                                     # n against w; eta = n_i / n_t
    c = -(w * n).sum(-1, keepdims=True); k = 1 - eta ** 2 * (1 - c ** 2)
    return eta * w + (eta * c - np.sqrt(np.maximum(k, 0))) * n


def classify(fix, flip):
    o, w = cam_rays(fix, flip)
    ts = hit_sphere(o, w); tf = np.where(w[..., 1] < 0, -o[..., 1] / np.minimum(w[..., 1], -1e-12), np.inf)
    obj = np.isfinite(ts) & (ts < tf); flo = np.isfinite(tf) & ~obj & (np.abs(o + tf[..., None] * w)[..., [0, 2]].max(-1) < 3)
    return o, w, ts, tf, obj, flo


def floor_reads(fix, level):
    m = np.load(A / f'mask_{fix}_diel_256.npz')['cls']
    best = None
    for flip in (False, True):
        o, w, ts, tf, obj, flo = classify(fix, flip)
        agree = ((obj == (m == 0)) & (flo == (m == 1))).mean()
        if best is None or agree > best[0]:
            best = (agree, flip)
    o, w, ts, tf, obj, flo = classify(fix, best[1])
    # object pixels: refract in, chord, refract out, then the floor
    p1 = o + np.where(np.isfinite(ts), ts, 0)[..., None] * w; n1 = (p1 - C0) / RAD
    w1 = refract(w, n1, 1 / ETA); w1 /= np.linalg.norm(w1, axis=-1, keepdims=True)
    tc = -2 * ((p1 - C0) * w1).sum(-1); p2 = p1 + tc[..., None] * w1; n2 = (p2 - C0) / RAD
    w2 = refract(w1, -n2, ETA); w2 /= np.linalg.norm(w2, axis=-1, keepdims=True)
    t2 = np.where(w2[..., 1] < 0, -p2[..., 1] / np.minimum(w2[..., 1], -1e-12), np.inf)
    x2o = p2 + np.where(np.isfinite(t2), t2, 0)[..., None] * w2; prev_o = p2
    x2f = o + np.where(np.isfinite(tf), tf, 0)[..., None] * w; prev_f = o
    x2 = np.where(obj[..., None], x2o, x2f); prev = np.where(obj[..., None], prev_o, prev_f)
    valid = (obj & np.isfinite(t2)) | flo
    h, _, _ = LEVELS[level]; nf = int(round(6 / h))
    ix = np.clip(np.floor((x2[..., 0] + 3) / h).astype(int), 0, nf - 1); iz = np.clip(np.floor((x2[..., 2] + 3) / h).astype(int), 0, nf - 1)
    pid = ix * nf + iz
    v = prev - x2; v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)        # floor frame n = +y, t = +x, b = n x t = (0, 0, -1)
    ring = np.clip(np.floor(np.maximum(v[..., 1], 0) * 4).astype(int), 0, 3)
    ang = np.arctan2(-v[..., 2], v[..., 0]); ang = np.where(ang < 0, ang + 2 * math.pi, ang)
    sec = np.clip(np.floor(ang / (2 * math.pi) * 16).astype(int), 0, 15)
    return pid, ring * 16 + sec, valid, best


def blocks(img, roi, k=8):
    H = img.shape[0] // k
    return img.reshape(H, k, H, k).mean((1, 3)), roi.reshape(H, k, H, k).mean((1, 3)) >= 0.5


out = {}
for fix in ('B', 'C'):
    mk = np.load(A / f'mask_{fix}_diel_256.npz'); cls, p = mk['cls'], mk['p']
    rois = {'object': cls == 0}
    for level in ('coarse', 'fine'):
        tab = np.load(Bd / f'table_{fix}_diel_{level}_s1.npz')['B'][:, :, 0, :].astype(np.float64).sum(-1)   # REACH, RGB sum [N, 64]
        nfl = int(round(6 / LEVELS[level][0])) ** 2
        fl = tab[:nfl]; iso = fl.mean(1); sd = fl.std(1, ddof=1)
        pid, bn, valid, (agree, flip) = floor_reads(fix, level)
        cell = fl[pid, bn]; err = np.where(valid, cell - iso[pid], 0.0)
        z = [np.load(Bd / f'readout_{fix}_diel_with_{fix}_diel_{level}_s1_spp512_s{s}.npz') for s in (3, 4)]
        tr = ((z[0]['reach'][..., 3:] + z[1]['reach'][..., 3:]) / 2).sum(-1); rd = ((z[0]['reach'][..., :3] + z[1]['reach'][..., :3]) / 2).sum(-1)
        c = (np.arange(int(round(6 / LEVELS[level][0]))) + .5) * LEVELS[level][0] - 3; X, Z = np.meshgrid(c, c, indexing='ij')
        near = (np.hypot(X, Z) < 0.45).ravel(); f = fl[near] / np.maximum(iso[near, None], 1e-30)
        e = {'floor_table_isotropy_near_sphere': {'ring_mean_over_patch_mean': [float(f[:, r * 16:(r + 1) * 16].mean()) for r in range(4)],
                                                  'sector_mean_over_patch_mean_range': [float(min(f[:, s::16].mean() for s in range(16))), float(max(f[:, s::16].mean() for s in range(16)))],
                                                  'per_cell_rel_dev_median_abs': float(np.median(np.abs(f - 1))), 'per_cell_rel_dev_std': float((f - 1).std())},
             'camera_orientation_agreement_with_mask': float(agree), 'samples_per_cell': int(np.load(Bd / f'table_{fix}_diel_{level}_s1.npz')['samples'])}
        for k, roi in rois.items():
            r = roi & valid
            # scale the table-noise error into readout units: readout ~= thr * cell; per ROI use the ratio readout / table value
            scale = rd[r].mean() / max(np.where(valid, cell, 0)[r].mean(), 1e-30)
            be, ok = blocks(np.where(r, err * scale, 0.0), r); bt, _ = blocks(tr, r)
            denom = bt[ok].mean()
            used = np.unique(pid[r]); cells = np.unique(pid[r] * 64 + bn[r])
            relcell = (sd[used] / np.maximum(iso[used], 1e-30))
            e[k] = {'pixels_traced': int(r.sum()), 'distinct_floor_patches_read': int(len(used)), 'distinct_cells_read': int(len(cells)),
                    'per_cell_rel_noise_median_over_read_patches': float(np.median(relcell)),
                    'table_noise_only_block_rel_rmse': float(np.sqrt((be[ok] ** 2).mean()) / max(denom, 1e-30)),
                    'blocks': int(ok.sum())}
        out[f'{fix}_{level}'] = e
json.dump(out, open(R / 'stageB_tablenoise_posthoc.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
