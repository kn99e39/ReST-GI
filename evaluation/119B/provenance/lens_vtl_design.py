"""VTL redesign (development, numpy only): pixel-centre rays of a candidate camera, forced-transmission chain through the refracting
lens (TIR -> reflection), landing point on the floor; fraction of lens pixels whose chain lands within FOCAL_R / ANNULUS_R of the
caustic centre; light-sphere occlusion check. Mirrors tracer_b.Ctx.through_floor (pixel centres, forced transmission, <= 8 events)."""
import math, sys
import numpy as np

R, RA, EDGE = 0.42, 0.20, 0.01
SAG = R - math.sqrt(R * R - RA * RA); HALF = SAG + EDGE / 2
ETA = 1.5
LC = np.array([0.45, 0.70, -0.60]); LIGHT = np.array([0.45, 1.65, -0.60]); RL = 0.15
K = np.array([0.45, 0.0, -0.60])
FOCAL_R, ANNULUS_R = 0.10, 0.30


def cam_rays(o, t, fov, res):
    o = np.asarray(o, float); t = np.asarray(t, float)
    f = t - o; f /= np.linalg.norm(f)
    up = np.array([0.0, 1.0, 0.0])
    r = np.cross(up, f); r /= np.linalg.norm(r)      # mitsuba look_at: left = cross(up, dir); x axis = left
    u = np.cross(f, r)
    tn = math.tan(math.radians(fov) / 2)
    ii, jj = np.meshgrid(np.arange(res), np.arange(res), indexing='xy')
    x = ((ii + 0.5) / res * 2 - 1) * tn
    y = ((jj + 0.5) / res * 2 - 1) * tn
    d = f[None, None] + (-x)[..., None] * r[None, None] + (-y)[..., None] * u[None, None]
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return np.broadcast_to(o, d.shape).reshape(-1, 3).copy(), d.reshape(-1, 3)


def sph_hits(o, d, c, r):
    oc = o - c; b = (oc * d).sum(1); cc = (oc * oc).sum(1) - r * r; disc = b * b - cc
    sq = np.sqrt(np.maximum(disc, 0))
    t0 = -b - sq; t1 = -b + sq
    ok = disc >= 0
    return np.where(ok, t0, np.inf), np.where(ok, t1, np.inf)


def lens_hit(o, d, c, eps=1e-7):
    """Nearest hit (t, normal outward, face) of rays o + t d (t > eps) with the lens surface at centre c."""
    ct = c + np.array([0, HALF - R, 0]); cb = c - np.array([0, HALF - R, 0])
    best = np.full(len(o), np.inf); nrm = np.zeros_like(o); face = np.full(len(o), -1)
    for top, cs in ((True, ct), (False, cb)):
        for t in sph_hits(o, d, cs, R):
            p = o + t[:, None] * d
            q = p - c
            ok = np.isfinite(t) & (t > eps) & ((q[:, 1] >= EDGE / 2) if top else (q[:, 1] <= -EDGE / 2)) & (np.hypot(q[:, 0], q[:, 2]) <= RA + 1e-9)
            upd = ok & (t < best)
            best = np.where(upd, t, best)
            n = (p - cs) / R
            nrm = np.where(upd[:, None], n, nrm); face = np.where(upd, 0 if top else 1, face)
    # rim cylinder about the y axis through c
    oq = o - c
    a = d[:, 0] ** 2 + d[:, 2] ** 2; b = oq[:, 0] * d[:, 0] + oq[:, 2] * d[:, 2]; cc = oq[:, 0] ** 2 + oq[:, 2] ** 2 - RA * RA
    disc = b * b - a * cc; sq = np.sqrt(np.maximum(disc, 0))
    for sgn in (-1, 1):
        t = np.where((disc >= 0) & (a > 1e-12), (-b + sgn * sq) / np.maximum(a, 1e-12), np.inf)
        p = o + t[:, None] * d; q = p - c
        ok = np.isfinite(t) & (t > eps) & (np.abs(q[:, 1]) <= EDGE / 2)
        upd = ok & (t < best)
        best = np.where(upd, t, best)
        n = np.stack([q[:, 0], np.zeros(len(q)), q[:, 2]], 1) / RA
        nrm = np.where(upd[:, None], n, nrm); face = np.where(upd, 2, face)
    return best, nrm, face


def refract(d, n, eta_rel):
    """d incident (unit), n facing against d; eta_rel = n1/n2. Returns (wo, tir)."""
    ci = -(d * n).sum(1)
    k = 1 - eta_rel ** 2 * (1 - ci ** 2)
    tir = k < 0
    eta_rel = np.broadcast_to(eta_rel, ci.shape)
    wt = eta_rel[:, None] * d + (eta_rel * ci - np.sqrt(np.maximum(k, 0)))[:, None] * n
    wr = d + 2 * ci[:, None] * n
    return np.where(tir[:, None], wr, wt), tir


def through(o, d, c, maxev=8):
    t, n, f = lens_hit(o, d, c)
    on = np.isfinite(t)
    p = o + np.where(on, t, 0)[:, None] * d
    inside = np.zeros(len(o), bool)
    act = on.copy(); ntir = np.zeros(len(o), int)
    for _ in range(maxev):
        nf = np.where(inside[:, None], -n, n)                 # normal facing the incident side
        eta = np.where(inside, ETA, 1 / ETA)
        wo, tir = refract(d, nf, eta)
        ntir += (tir & act)
        inside = np.where(act & ~tir, ~inside, inside)
        d = np.where(act[:, None], wo, d)
        o2 = p + d * 1e-6
        t, n, f = lens_hit(o2, d, c)
        hit = np.isfinite(t)
        p = np.where((act & hit)[:, None], o2 + np.where(hit, t, 0)[:, None] * d, p)
        act = act & hit
        if not act.any():
            break
    # left the lens (or still trapped): floor landing
    tf = np.where(d[:, 1] < -1e-9, -p[:, 1] / np.minimum(d[:, 1], -1e-9), np.inf)
    P = p + np.where(np.isfinite(tf), tf, 0)[:, None] * d
    ok = on & ~act & np.isfinite(tf) & ~inside
    P[~ok] = np.nan
    return on, P, ntir


def light_occl(o, d, tl):
    t0, _ = sph_hits(o, d, LIGHT, RL)
    return np.isfinite(t0) & (t0 > 0) & (t0 < tl)


def evaluate(o, t, fov, res=128, c=LC, verbose=False):
    O, D = cam_rays(o, t, fov, res)
    tl, _, _ = lens_hit(O, D, c)
    on = np.isfinite(tl)
    occ = light_occl(O, D, np.where(on, tl, np.inf)) & on
    _, P, ntir = through(O, D, c)
    dk = np.hypot(P[:, 0] - K[0], P[:, 2] - K[2])
    lens = on & ~occ
    foc = lens & (dk <= FOCAL_R); ann = lens & (dk > FOCAL_R) & (dk <= ANNULUS_R)
    r = {'o': o, 'fov': fov, 'lens_pix': int(lens.sum()), 'lens_frac': lens.mean(), 'occluded': int(occ.sum()),
         'through_focal': int(foc.sum()), 'through_annulus': int(ann.sum()),
         'focal_frac_of_lens': foc.sum() / max(lens.sum(), 1), 'tir_any': float((ntir[lens] > 0).mean()) if lens.any() else 0,
         'land_med_dk': float(np.nanmedian(dk[lens])) if lens.any() else float('nan')}
    return r


if __name__ == '__main__':
    print('current VTL', evaluate([0.58, 1.30, -0.45], K, 34.0))
    best = []
    for yc in (1.55, 1.65, 1.75, 1.85, 1.95):
        for dd in (0.17, 0.2, 0.25, 0.3, 0.4, 0.5):
            for az in (0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4, math.pi):
                o = [LC[0] + dd * math.cos(az), yc, LC[2] + dd * math.sin(az)]
                if np.linalg.norm(np.array(o) - LIGHT) < RL + 0.02:
                    continue
                dist = np.linalg.norm(np.array(o) - LC)
                fov = 2 * math.degrees(math.atan(0.24 / dist))
                r = evaluate(o, LC, fov)
                best.append((r['through_focal'], r))
    best.sort(key=lambda x: -x[0])
    for _, r in best[:12]:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
