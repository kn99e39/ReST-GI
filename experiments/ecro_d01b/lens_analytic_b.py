"""WL119B (D01B) lens fixture: independent exact-geometry qualification (numpy only; no Mitsuba, no torch).

Why. Every WL119B lens measurement comes from the Mitsuba tracer (tracer_b). The tracer sees the biconvex lens as the triangulated,
FLAT-SHADED mesh of lens_b.mesh / write_ply (MESH_RINGS x MESH_SEG facets per cap, rings uniform in the polar angle, facet normals;
facet tilt against the analytic surface <= 0.27 deg on the caps, asserted <= 0.3 deg by lens_b.selftest, and 0.47 deg on the rim
facets), refracted by Mitsuba's smooth dielectric BSDF. This script recomputes the same first-event floor caustic and the
lens's paraxial optics from the ANALYTIC surface. It shares nothing with the tracer except the fixture constants: no mesh, no Mitsuba
BSDF, no Mitsuba sampler. Agreement qualifies the fixture (mesh, facet normals and the tracer's photon estimator). A disagreement
locates a fixture defect before it is read as a transport result.

Geometry (lens_b constants imported, never copied). The lens at centre c is the convex intersection of the two cap balls (radius
R_CURV, centres lens_b.cap_centres(c)) and the infinite cylinder r <= R_AP about the +y axis through c. Its boundary faces are
  top cap     the top sphere where y >= c.y + EDGE/2,
  bottom cap  the bottom sphere where y <= c.y - EDGE/2,
  rim         the cylinder r = R_AP where |y - c.y| <= EDGE/2.
Ray / face intersections are exact quadratics in float64. IOR 1.5 inside (--ior), 1.0 outside.
Light: the WL119A fixture light (common_d01.FIX_LIGHT / R_LIGHT, cross-checked when importable): a Lambertian sphere of radius 0.15
centred at (0.45, 1.65, -0.60) with radiance 60, total flux L * pi * 4 pi r^2. Floor: the infinite plane y = 0. Walls and ceiling are
ignored: only first floor hits matter, and every window hit is reached on a straight path inside the room.

What is computed
 1. Light tracing: the estimator of tracer_b.floor_photons, implemented independently. Uniform points on the light sphere, cosine
    directions about the outward normal, photon flux = total flux / N. Photons that miss the lens deposit at their floor hit in the
    DIRECT map. Photons that hit it follow exact Snell refraction or mirror reflection. Reflection is chosen with probability F, the
    exact unpolarized Fresnel reflectance (mean of s and p, Mitsuba's dielectric formula; TIR gives F = 1, IOR 1 gives F = 0), in
    importance mode (weight 1, no 1 / eta^2), for at most 64 interactions. A photon that leaves the lens moving down deposits in the
    OBJECT map at its floor hit; one that leaves upward is discarded. By convexity, a photon that has left never meets the lens again.
 2. Maps: 5 mm cells on the 1 m x 1 m window centred at (LENS_C.x, LENS_C.z) for BOTH poses (as the stageA_b 'photons' job).
    Irradiance is in W/m^2, indexed [iz, ix] as in tracer_b.floor_photons. R replicas use independent numpy SeedSequence streams.
 3. Focal metrics, per replica and as mean and replica std, computed two ways:
    (a) from the maps (map_metrics; cells taken as uniform; reusable on the tracer's maps);
    (b) from the exact photon floor positions (no binning; through-lens power and annulus without window clipping).
    The metrics: through-lens floor power and its fraction of the flux incident on the lens; the object-map centroid; r50 / r80 about
    it; concentration = (object + direct) power in the r50 disc / analytic no-lens power there (E0 = pi L r^2 h / D^3, cells integrated
    exactly through the rectangle solid angle); shadow-annulus deficit = no-lens minus with-lens power in FOCAL_R < d <= ANNULUS_R
    about the chief-ray foot (the floor point on the line from the light centre through the lens centre).
 4. Point source at the light centre:
    - a narrow ring pencil within 1 % of R_AP of the axis line (source -> lens centre), traced with forced refraction, gives the
      paraxial image (least-squares crossing, extrapolated to zero ring height);
    - the thick-lens lensmaker focal length with the centre thickness 2 * HALF, its principal planes and the paraxial image it
      predicts;
    - the radius at y = 0 containing 80 % of the rays of an isotropic point source filling the lens (refraction-only chains; TIR is
      followed).
 5. Self-tests (asserted and printed):
    - Fresnel: normal incidence ((n-1)/(n+1))^2 = 0.04, the trigonometric form, reciprocity, TIR, the index-matched case;
    - Snell on random rays: |n1 sin t1 - n2 sin t2| < 1e-10, coplanarity, the reflection law;
    - emission sampling;
    - geometry: entry / exit points lie on the declared faces, chords, Monte Carlo volume vs the analytic volume;
    - energy with an index-matched lens (IOR 1.0): every lens photon lands exactly on its straight-line floor point; the pooled window
      power matches the analytic no-lens map within 3 sigma; block chi^2;
    - every entering photon leaves or exceeds 64 interactions (exceeded < 1e-4 of entering photons, none lost);
    - the paraxial trace matches the thick-lens formula.

Usage:  python lens_analytic_b.py OUT.json [--n N] [--reps R] [--pose LZ|LZ_moved] [--ior 1.5] [--seed S] [--selftest-n N]
Writes OUT.json (configuration, self-tests, per-replica and summary metrics, point-source optics) and OUT.npz. OUT.npz holds the mean
maps 'direct' and 'object' [W/m^2], the analytic no-lens map 'nolens', and 'grid' as JSON (tracer_b format), plus 'meta'. N accepts
4194304, 2**22 or 1<<22. Defaults: N = 2**22 photons per replica, R = 4, which takes seconds on a laptop CPU. A server run may use more
photons (e.g. --n 2**26); metric noise scales as 1 / sqrt(N R).
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True                   # importing the fixture modules must not write caches into the repository
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import lens_b as LB  # noqa: E402

# ------------------------------------------------------------------------------------------------ fixture constants (brief values)
LIGHT_C = np.array([0.45, 1.65, -0.60])          # WL119A fixture light centre (common_d01.FIX_LIGHT['pos'])
LIGHT_R = 0.15                                    # common_d01.R_LIGHT
LIGHT_L = 60.0                                    # uniform white radiance
FLUX_TOTAL = LIGHT_L * math.pi * 4 * math.pi * LIGHT_R ** 2
FOCAL_R, ANNULUS_R = 0.10, 0.30                  # common_b.FOCAL_R / ANNULUS_R
WIN_HALF, CELL = 0.5, 0.005                      # floor window half size and cell size (m)
MAX_INT = 64                                      # dielectric interactions per photon
R_KEEP = 0.60                                     # direct-photon floor positions are kept within this distance of the chief-ray foot
                                                  # (covers the annulus and the r50 disc, also of an index-matched --ior 1.0 run)
POSES = {'LZ': LB.LENS_C, 'LZ_moved': LB.LENS_C_MOVED}
FACES = ('top', 'bottom', 'rim')
EPS = 1e-9                                        # m, minimum travel between two interactions (drops the grazing root at the start)


# ------------------------------------------------------------------------------------------------ exact lens geometry
def _roots(a, b, c0):
    """Sorted real roots (lo, hi) of a t^2 + 2 b t + c0 = 0 (a >= 0; numerically stable form); no real root -> (inf, -inf)."""
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        disc = b * b - a * c0
        ok = disc >= 0
        q = -(b + np.copysign(np.sqrt(np.where(ok, disc, 0.0)), b))
        t1 = q / a
        t2 = np.where(q != 0, c0 / np.where(q != 0, q, 1.0), 0.0)
        lo, hi = np.minimum(t1, t2), np.maximum(t1, t2)
    return np.where(ok, lo, np.inf), np.where(ok, hi, -np.inf)


class Lens:
    """Exact biconvex lens at centre c (lens_b constants): the convex intersection of the top ball, the bottom ball and the cylinder.
    Constraint / face index: 0 top cap (top ball), 1 bottom cap (bottom ball), 2 rim (cylinder)."""

    def __init__(self, c, ior):
        self.c = np.asarray(c, np.float64)
        ct, cb = LB.cap_centres(self.c)
        self.ct, self.cb = np.asarray(ct, np.float64), np.asarray(cb, np.float64)
        self.ior = float(ior)
        self.rb = math.hypot(LB.R_AP, LB.EDGE / 2) * (1 + 1e-9)     # bounding sphere about c (prefilter only)

    def bounds(self, o, d):
        """Entry / exit parameters [n, 3] of the three constraints along rays o + t d (unit d); a missed constraint is (inf, -inf)."""
        lo = np.empty((len(o), 3)); hi = np.empty((len(o), 3))
        for k, cc in ((0, self.ct), (1, self.cb)):
            q = o - cc
            lo[:, k], hi[:, k] = _roots(np.ones(len(o)), np.einsum('ij,ij->i', q, d), np.einsum('ij,ij->i', q, q) - LB.R_CURV ** 2)
        qx, qz = o[:, 0] - self.c[0], o[:, 2] - self.c[2]
        a = d[:, 0] ** 2 + d[:, 2] ** 2
        c0 = qx * qx + qz * qz - LB.R_AP ** 2
        l2, h2 = _roots(a, d[:, 0] * qx + d[:, 2] * qz, c0)
        vert = a == 0.0                                  # parallel to the axis: inside the cylinder for every t, or never
        lo[:, 2] = np.where(vert, np.where(c0 <= 0, -np.inf, np.inf), l2)
        hi[:, 2] = np.where(vert, np.where(c0 <= 0, np.inf, -np.inf), h2)
        return lo, hi

    def enter(self, o, d):
        """Exterior rays: (hit, t, face) of the first boundary point (convex body: the largest entry parameter, before every exit)."""
        lo, hi = self.bounds(o, d)
        f = lo.argmax(1)
        t = lo[np.arange(len(o)), f]
        return np.isfinite(t) & (t > EPS) & (t < hi.min(1)), t, f

    def leave(self, o, d):
        """Interior rays starting on the boundary and heading inwards: (t, face) of the next boundary point (the smallest exit
        parameter beyond EPS; the root ~0 of the face the ray starts on is excluded). t = inf if none is found."""
        _, hi = self.bounds(o, d)
        hi = np.where(hi > EPS, hi, np.inf)
        f = hi.argmin(1)
        return hi[np.arange(len(o)), f], f

    def normal(self, p, f):
        """Analytic outward normals at boundary points p of faces f."""
        n = p - np.where((f == 0)[:, None], self.ct, np.where((f == 1)[:, None], self.cb, self.c))
        n[f == 2, 1] = 0.0
        return n / np.linalg.norm(n, axis=1, keepdims=True)

    def inside(self, p, tol=0.0):
        """Points at least tol inside all three constraints."""
        r = np.hypot(p[:, 0] - self.c[0], p[:, 2] - self.c[2])
        return ((np.linalg.norm(p - self.ct, axis=1) <= LB.R_CURV - tol) & (np.linalg.norm(p - self.cb, axis=1) <= LB.R_CURV - tol)
                & (r <= LB.R_AP - tol))

    def face_residual(self, p, f):
        """Residual (m) of points p from their declared face f by the brief's face definitions: 0 for exact boundary points."""
        e = LB.EDGE / 2
        dt = np.linalg.norm(p - self.ct, axis=1) - LB.R_CURV
        db = np.linalg.norm(p - self.cb, axis=1) - LB.R_CURV
        r = np.hypot(p[:, 0] - self.c[0], p[:, 2] - self.c[2]); y = p[:, 1] - self.c[1]
        pos = lambda x: np.maximum(x, 0.0)  # noqa: E731
        top = np.maximum.reduce([np.abs(dt), pos(e - y), pos(r - LB.R_AP), pos(db)])
        bot = np.maximum.reduce([np.abs(db), pos(y + e), pos(r - LB.R_AP), pos(dt)])
        rim = np.maximum.reduce([np.abs(r - LB.R_AP), pos(np.abs(y) - e), pos(dt), pos(db)])
        return np.choose(f, [top, bot, rim])


# ------------------------------------------------------------------------------------------------ smooth dielectric interface
def fresnel(cos_i, eta):
    """Unpolarized Fresnel reflectance (mean of s and p, Mitsuba's dielectric formula) for incidence cosines cos_i in [0, 1] and the
    relative index eta = n_transmitted / n_incident. Returns (F, cos_t). TIR gives F = 1 and cos_t = 0; eta = 1 gives F = 0 (index
    matched); cos_i = 0 gives F = 1."""
    cos_i = np.asarray(cos_i, np.float64)
    eta = np.broadcast_to(np.asarray(eta, np.float64), cos_i.shape)
    cos_t = np.sqrt(np.maximum(1.0 - (1.0 - cos_i * cos_i) / (eta * eta), 0.0))
    with np.errstate(divide='ignore', invalid='ignore'):
        rs = (cos_i - eta * cos_t) / (cos_i + eta * cos_t)
        rp = (eta * cos_i - cos_t) / (eta * cos_i + cos_t)
    F = np.where(cos_i == 0, 1.0, 0.5 * (rs * rs + rp * rp))
    return np.where(eta == 1.0, 0.0, F), cos_t


def scatter(d, n_out, inside, ior, u=None):
    """One smooth-dielectric interaction.
    d: unit incoming directions. n_out: outward lens normals. inside: the ray travels inside the glass (bool or [n]).
    u: uniform numbers; reflect iff u < F (Mitsuba's lobe choice; importance mode, weight 1). u = None forces refraction unless TIR.
    Returns (outgoing unit directions, reflected, tir, F, d . n_out)."""
    cd = np.einsum('ij,ij->i', d, n_out)
    nn = np.where((cd < 0)[:, None], n_out, -n_out)              # normal on the incident side
    cos_i = np.abs(cd)
    eta = np.where(np.broadcast_to(inside, cd.shape), 1.0 / ior, ior)   # n_t / n_i
    F, cos_t = fresnel(cos_i, eta)
    tir = (1.0 - cos_i * cos_i) > eta * eta
    refl = tir if u is None else (u < F)
    e = 1.0 / eta                                                 # n_i / n_t
    w = np.where(refl[:, None], d + (2.0 * cos_i)[:, None] * nn, e[:, None] * d + (e * cos_i - cos_t)[:, None] * nn)
    return w / np.linalg.norm(w, axis=1, keepdims=True), refl, tir, F, cd


def trace_lens(lens, p, d, face, rng=None, max_int=MAX_INT):
    """Follow rays from their first contact with the lens (outside, at p on face, direction d) through at most max_int interactions.
    rng: Fresnel lobe choice (reflect iff u < F). rng = None forces refraction unless TIR (image-forming chains).
    Returns:
      status      1 left the lens, 2 still inside after max_int interactions, 3 lost (no exit found)
      xp, xd      exit point and direction of the leavers
      nint        number of interactions
      tir         any TIR on the path
      first_refl  the first interaction was an external reflection
      mismatch    interactions where the geometric side (d . n) contradicts the inside / outside state."""
    n = len(p)
    st = np.zeros(n, np.int8); nint = np.zeros(n, np.int32)
    tir_any = np.zeros(n, bool); first_refl = np.zeros(n, bool)
    xp = np.full((n, 3), np.nan); xd = np.full((n, 3), np.nan)
    act, P, D, Fc, inside, mism = np.arange(n), p, d, face, False, 0
    for k in range(max_int):
        if len(act) == 0:
            break
        W, refl, tir, _, cd = scatter(D, lens.normal(P, Fc), inside, lens.ior, None if rng is None else rng.random(len(act)))
        mism += int(np.count_nonzero((cd > 0) != inside))
        nint[act] += 1; tir_any[act] |= tir
        if k == 0:
            first_refl[act] = refl
        left = ~refl if inside else refl
        g = act[left]; xp[g] = P[left]; xd[g] = W[left]; st[g] = 1
        stay = ~left
        act, P, D, inside = act[stay], P[stay], W[stay], True
        if len(act) == 0:
            break
        t, Fc = lens.leave(P, D)
        lost = ~np.isfinite(t)
        if lost.any():
            st[act[lost]] = 3
            ok = ~lost
            act, P, D, Fc, t = act[ok], P[ok], D[ok], Fc[ok], t[ok]
        P = P + t[:, None] * D
    st[act] = 2
    return {'status': st, 'xp': xp, 'xd': xd, 'nint': nint, 'tir': tir_any, 'first_refl': first_refl, 'mismatch': mism}


# ------------------------------------------------------------------------------------------------ light, floor, analytic no-lens field
def onb(n):
    """Orthonormal tangents (t, b) of unit vectors n [k, 3] (Duff et al. 2017)."""
    sgn = np.where(n[:, 2] >= 0, 1.0, -1.0)
    a = -1.0 / (sgn + n[:, 2])
    b = n[:, 0] * n[:, 1] * a
    return (np.stack([1.0 + sgn * n[:, 0] ** 2 * a, sgn * b, -sgn * n[:, 0]], 1),
            np.stack([b, sgn + n[:, 1] ** 2 * a, -n[:, 1]], 1))


def emit(rng, n):
    """n photons of the spherical Lambertian light: (origins on the sphere, unit directions cosine-distributed about the normal)."""
    u = rng.random((4, n))
    y = 1.0 - 2.0 * u[0]
    s = np.sqrt(np.maximum(0.0, 1.0 - y * y)); ph = 2 * math.pi * u[1]
    nrm = np.stack([s * np.cos(ph), y, s * np.sin(ph)], 1)
    r = np.sqrt(u[2]); ph2 = 2 * math.pi * u[3]
    t, b = onb(nrm)
    d = (r * np.cos(ph2))[:, None] * t + (r * np.sin(ph2))[:, None] * b + np.sqrt(np.maximum(0.0, 1.0 - u[2]))[:, None] * nrm
    return LIGHT_C + LIGHT_R * nrm, d


def grid_def():
    """The floor window of tracer_b.floor_photons as stageA_b calls it: centre (LENS_C.x, LENS_C.z) for every pose."""
    return {'centre_xz': [float(LB.LENS_C[0]), float(LB.LENS_C[2])], 'half': WIN_HALF, 'cell': CELL, 'ng': int(round(2 * WIN_HALF / CELL))}


def bin_index(x, z, grid):
    """(flat cell index iz * ng + ix of the in-window points, in-window mask) as tracer_b.floor_photons."""
    ng, cell = grid['ng'], grid['cell']
    fx = (x - (grid['centre_xz'][0] - grid['half'])) / cell
    fz = (z - (grid['centre_xz'][1] - grid['half'])) / cell
    inw = (fx >= 0) & (fx < ng) & (fz >= 0) & (fz < ng)
    ix = np.minimum(fx[inw].astype(np.int64), ng - 1); iz = np.minimum(fz[inw].astype(np.int64), ng - 1)
    return iz * ng + ix, inw


def cell_centres(grid):
    ng, cell, half = grid['ng'], grid['cell'], grid['half']
    return (grid['centre_xz'][0] - half + cell * (np.arange(ng) + 0.5), grid['centre_xz'][1] - half + cell * (np.arange(ng) + 0.5))


def chief_foot(c):
    """Floor point (x, z) on the line from the light centre through the lens centre c."""
    c = np.asarray(c, np.float64); d = c - LIGHT_C
    p = c + d * (c[1] / -d[1])
    return np.array([p[0], p[2]])


def nolens_map(grid):
    """Analytic no-lens floor irradiance [W/m^2] as cell averages [ng, ng] ([iz, ix]).
    E0 = pi L r^2 h / D^3 is exact for a uniform sphere wholly above the floor horizon. Each cell is integrated exactly through the
    rectangle solid angle G(x, z) = atan(x z / (h sqrt(h^2 + x^2 + z^2))) seen from the light centre."""
    ng, cell, half, h = grid['ng'], grid['cell'], grid['half'], LIGHT_C[1]
    X, Z = np.meshgrid(grid['centre_xz'][0] - half + cell * np.arange(ng + 1) - LIGHT_C[0],
                       grid['centre_xz'][1] - half + cell * np.arange(ng + 1) - LIGHT_C[2])
    G = np.arctan(X * Z / (h * np.sqrt(h * h + X * X + Z * Z)))
    return math.pi * LIGHT_L * LIGHT_R ** 2 * (G[1:, 1:] - G[1:, :-1] - G[:-1, 1:] + G[:-1, :-1]) / (cell * cell)


_GLX, _GLW = np.polynomial.legendre.leggauss(64)


def nolens_disc_power(centre, r, nphi=256):
    """Analytic no-lens power [W] on the floor disc of radius r about centre (x, z): Gauss-Legendre in radius x trapezoid in angle."""
    if r <= 0:
        return 0.0
    rho = 0.5 * r * (_GLX + 1); wr = 0.5 * r * _GLW
    ph = 2 * math.pi * np.arange(nphi) / nphi
    qx = centre[0] - LIGHT_C[0] + rho[:, None] * np.cos(ph); qz = centre[1] - LIGHT_C[2] + rho[:, None] * np.sin(ph)
    h = LIGHT_C[1]
    E = math.pi * LIGHT_L * LIGHT_R ** 2 * h / (h * h + qx * qx + qz * qz) ** 1.5
    return float((E.mean(1) * 2 * math.pi * rho) @ wr)


# ------------------------------------------------------------------------------------------------ metrics
def disc_coverage(grid, centre, r, sub=8):
    """Fraction of each cell's area within distance r of centre (x, z), [ng, ng] ([iz, ix]). Cells crossed by the circle are
    sub-sampled with sub x sub points."""
    xc, zc = cell_centres(grid); h = grid['cell'] / 2
    dx, dz = np.abs(xc - centre[0]), np.abs(zc - centre[1])
    dmin = np.hypot(np.maximum(dz - h, 0)[:, None], np.maximum(dx - h, 0)[None, :])
    dmax = np.hypot((dz + h)[:, None], (dx + h)[None, :])
    cov = (dmax <= r).astype(np.float64)
    iz, ix = np.nonzero((dmin < r) & (dmax > r))
    if len(iz):
        s = grid['cell'] * ((np.arange(sub) + 0.5) / sub - 0.5)
        px = xc[ix][:, None, None] + s[None, None, :]; pz = zc[iz][:, None, None] + s[None, :, None]
        cov[iz, ix] = ((px - centre[0]) ** 2 + (pz - centre[1]) ** 2 <= r * r).mean((1, 2))
    return cov


def map_radius_quantiles(power, grid, centre, qs, sub=8):
    """Radii about centre containing the fractions qs of a map's total, with each cell's content spread uniformly (sub x sub points)."""
    xc, zc = cell_centres(grid)
    iz, ix = np.nonzero(power > 0)
    s = grid['cell'] * ((np.arange(sub) + 0.5) / sub - 0.5)
    dist = np.hypot(xc[ix][:, None, None] + s[None, None, :] - centre[0], zc[iz][:, None, None] + s[None, :, None] - centre[1]).ravel()
    wgt = np.repeat(power[iz, ix] / sub ** 2, sub * sub)
    o = np.argsort(dist, kind='stable')
    cs = np.cumsum(wgt[o])
    return [float(np.interp(q * cs[-1], cs, dist[o])) for q in qs]


def map_metrics(direct, obj, grid, foot, incident=None, nolens=None, sub=8):
    """Focal metrics from floor maps (irradiance [W/m^2], [iz, ix], the tracer_b.floor_photons convention); usable on the tracer's
    maps. Cells are taken as uniform (sub-sampled at disc boundaries). incident: flux incident on the lens [W], when known."""
    A = grid['cell'] ** 2
    nol = nolens_map(grid) if nolens is None else nolens
    xc, zc = cell_centres(grid)
    p_obj = float(obj.sum() * A)
    cen = np.array([(obj.sum(0) * xc).sum(), (obj.sum(1) * zc).sum()]) / obj.sum()
    r50, r80 = map_radius_quantiles(obj, grid, cen, (0.5, 0.8), sub)
    cov = disc_coverage(grid, cen, r50, sub)
    a_disc = float(cov.sum() * A)
    p_disc = float(((obj + direct) * cov).sum() * A); p0_disc = float((nol * cov).sum() * A)
    cov_a = disc_coverage(grid, foot, ANNULUS_R, sub) - disc_coverage(grid, foot, FOCAL_R, sub)
    p_ann = float(((obj + direct) * cov_a).sum() * A); p0_ann = float((nol * cov_a).sum() * A)
    return {'through_lens_power_W': p_obj, 'through_lens_frac_of_incident': None if not incident else p_obj / incident,
            'centroid_x': float(cen[0]), 'centroid_z': float(cen[1]), 'centroid_dist_from_foot': float(np.hypot(*(cen - foot))),
            'r50': r50, 'r80': r80,
            'disc_power_W': p_disc, 'disc_nolens_power_W': p0_disc, 'disc_mean_irr': p_disc / a_disc, 'disc_nolens_mean_irr': p0_disc / a_disc,
            'concentration': p_disc / p0_disc, 'disc_window_coverage': a_disc / (math.pi * r50 ** 2),
            'annulus_power_W': p_ann, 'annulus_nolens_power_W': p0_ann, 'annulus_deficit_W': p0_ann - p_ann,
            'annulus_deficit_frac': (p0_ann - p_ann) / p0_ann,
            'annulus_window_coverage': float(cov_a.sum() * A / (math.pi * (ANNULUS_R ** 2 - FOCAL_R ** 2)))}


def photon_metrics(obj_xz, dir_xz, w, foot, grid, incident):
    """Metrics from exact photon floor positions.
    obj_xz: every through-lens floor hit. dir_xz: the direct floor hits within R_KEEP of the chief-ray foot. w: flux per photon [W].
    Centroid, r50 and r80 use the object photons inside the map window (as the map does). Through-lens power, r50-disc power and the
    annulus use every photon: no window clipping, no binning; the no-lens powers are the exact disc integrals."""
    _, inw = bin_index(obj_xz[:, 0], obj_xz[:, 1], grid)
    ow = obj_xz[inw]
    cen = ow.mean(0)
    r50, r80 = (float(v) for v in np.quantile(np.hypot(*(ow - cen).T), [0.5, 0.8]))
    if np.hypot(*(cen - foot)) + r50 >= R_KEEP:
        raise RuntimeError('r50 disc reaches beyond the stored direct photons (R_KEEP)')
    within = lambda xz, c, r: int(np.count_nonzero(np.hypot(*(xz - c).T) <= r))  # noqa: E731
    p_disc = w * (within(obj_xz, cen, r50) + within(dir_xz, cen, r50)); p0_disc = nolens_disc_power(cen, r50)
    n_ann = sum(within(xz, foot, ANNULUS_R) - within(xz, foot, FOCAL_R) for xz in (obj_xz, dir_xz))
    p_ann = w * n_ann
    p0_ann = nolens_disc_power(foot, ANNULUS_R) - nolens_disc_power(foot, FOCAL_R)
    p_obj = w * len(obj_xz)
    return {'through_lens_power_W': p_obj, 'through_lens_frac_of_incident': p_obj / incident,
            'through_lens_outside_window_frac': 1.0 - len(ow) / len(obj_xz),
            'centroid_x': float(cen[0]), 'centroid_z': float(cen[1]), 'centroid_dist_from_foot': float(np.hypot(*(cen - foot))),
            'r50': r50, 'r80': r80,
            'disc_power_W': p_disc, 'disc_nolens_power_W': p0_disc, 'concentration': p_disc / p0_disc,
            'annulus_power_W': p_ann, 'annulus_nolens_power_W': p0_ann, 'annulus_deficit_W': p0_ann - p_ann,
            'annulus_deficit_frac': (p0_ann - p_ann) / p0_ann}


def summarize(rows):
    """{key: {mean, std (replica std, ddof 1), values}} over a list of flat metric dicts."""
    out = {}
    for k in rows[0]:
        v = [r[k] for r in rows]
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            a = np.asarray(v, np.float64)
            out[k] = {'mean': float(a.mean()), 'std': float(a.std(ddof=1)) if len(a) > 1 else None, 'values': [float(x) for x in a]}
    return out


# ------------------------------------------------------------------------------------------------ light tracing
def run_replica(lens, n_total, seed, grid, foot, chunk):
    """One replica of the photon estimator: integer count maps (direct, object), photon floor positions, path statistics."""
    rng = np.random.default_rng(seed)
    ng = grid['ng']; w = FLUX_TOTAL / n_total
    cnt_d = np.zeros(ng * ng, np.int64); cnt_o = np.zeros(ng * ng, np.int64)
    keep_d, keep_o = [], []
    c = dict.fromkeys(('emitted', 'down', 'lens', 'obj_floor', 'obj_window', 'obj_up', 'exceeded', 'lost', 'tir', 'first_refl',
                       'direct_window', 'interactions', 'side_mismatch'), 0)
    first_face = np.zeros(3, np.int64); hist = np.zeros(MAX_INT + 1, np.int64); dev_max = 0.0
    done = 0
    while done < n_total:
        n = min(chunk, n_total - done); done += n
        o, d = emit(rng, n)
        c['emitted'] += n
        m = d[:, 1] < 0
        o, d = o[m], d[m]; c['down'] += len(o)
        ts = -o[:, 1] / d[:, 1]
        xs, zs = o[:, 0] + ts * d[:, 0], o[:, 2] + ts * d[:, 2]             # straight-line floor hits
        q = o - lens.c; b = np.einsum('ij,ij->i', q, d)
        cand = np.flatnonzero((b < 0) & (b * b >= np.einsum('ij,ij->i', q, q) - lens.rb ** 2))
        hit_c, t_in, f_in = lens.enter(o[cand], d[cand])
        hit = cand[hit_c]; t_in, f_in = t_in[hit_c], f_in[hit_c]
        direct = np.ones(len(o), bool); direct[hit] = False
        xd_, zd_ = xs[direct], zs[direct]
        idx, _ = bin_index(xd_, zd_, grid)
        cnt_d += np.bincount(idx, minlength=ng * ng); c['direct_window'] += len(idx)
        near = np.hypot(xd_ - foot[0], zd_ - foot[1]) <= R_KEEP
        keep_d.append(np.stack([xd_[near], zd_[near]], 1))
        c['lens'] += len(hit); first_face += np.bincount(f_in, minlength=3)
        tr = trace_lens(lens, o[hit] + t_in[:, None] * d[hit], d[hit], f_in, rng)
        st = tr['status']; left = st == 1
        down = left & (tr['xd'][:, 1] < 0)
        c['obj_up'] += int(np.count_nonzero(left & ~down)); c['exceeded'] += int(np.count_nonzero(st == 2))
        c['lost'] += int(np.count_nonzero(st == 3)); c['tir'] += int(tr['tir'].sum()); c['first_refl'] += int(tr['first_refl'].sum())
        c['interactions'] += int(tr['nint'].sum()); c['side_mismatch'] += tr['mismatch']
        hist += np.bincount(tr['nint'][left], minlength=MAX_INT + 1)
        xp, xdir = tr['xp'][down], tr['xd'][down]
        tf = -xp[:, 1] / xdir[:, 1]
        xo, zo = xp[:, 0] + tf * xdir[:, 0], xp[:, 2] + tf * xdir[:, 2]
        c['obj_floor'] += len(xo)
        idx, _ = bin_index(xo, zo, grid)
        cnt_o += np.bincount(idx, minlength=ng * ng); c['obj_window'] += len(idx)
        keep_o.append(np.stack([xo, zo], 1))
        if lens.ior == 1.0 and len(xo):                                    # null interface: the traced landing must be the straight one
            dev_max = max(dev_max, float(np.hypot(xo - xs[hit][down], zo - zs[hit][down]).max()))
    return {'cnt_d': cnt_d, 'cnt_o': cnt_o, 'keep_d': np.concatenate(keep_d), 'keep_o': np.concatenate(keep_o), 'counts': c,
            'first_face': dict(zip(FACES, first_face.tolist())), 'hist': hist, 'w': w, 'dev_max': dev_max}


# ------------------------------------------------------------------------------------------------ point-source optics
def lsq_point(P, D):
    """Least-squares point of the lines P + t D (unit D) and the rms distance of the lines from it."""
    M = np.eye(3)[None] - D[:, :, None] * D[:, None, :]
    x = np.linalg.solve(M.sum(0), np.einsum('kij,kj->i', M, P))
    v = x - P
    dist = np.linalg.norm(v - np.einsum('ki,ki->k', v, D)[:, None] * D, axis=1)
    return x, float(np.sqrt((dist ** 2).mean()))


def thick_lens(ior, src_dist):
    """Paraxial optics of the symmetric biconvex lens from the lensmaker equation with the actual centre thickness t = 2 * HALF:
    1/f = (n-1) [2/R - (n-1) t / (n R^2)]. Source on the lens axis at src_dist from the lens centre. Distances in m along the axis,
    positive away from the source."""
    n, R, t = float(ior), LB.R_CURV, 2 * LB.HALF
    if n == 1.0:
        return None
    P1 = P2 = (n - 1) / R
    P = P1 + P2 - (t / n) * P1 * P2
    f = 1 / P
    h1, h2 = f * (t / n) * P2, f * (t / n) * P1          # front vertex -> H1 (into the lens); H2 -> back vertex
    s_o = src_dist - LB.HALF + h1
    s_i = 1 / (P - 1 / s_o)
    return {'ior': n, 'centre_thickness_m': t, 'f_eff_m': f, 'f_thin_lens_m': R / (2 * (n - 1)), 'front_vertex_to_H1_m': h1,
            'H2_to_back_vertex_m': h2, 'back_focal_length_m': f - h2, 'source_to_H1_m': s_o, 'H2_to_image_m': s_i,
            'image_from_centre_m': LB.HALF - h2 + s_i, 'image_from_back_vertex_m': s_i - h2}


def paraxial(lens, src, fracs=(0.25, 0.5, 1.0), naz=16):
    """Ring pencils from the point src aimed at heights rho = frac * 1 % of R_AP about the lens centre, on the plane normal to the axis
    line src -> lens centre. Forced refraction (TIR followed). Gives the least-squares crossing per ring and its rho -> 0 limit
    (linear in rho^2). axial = distance of the crossing from the lens centre along the axis line, positive away from the source."""
    src = np.asarray(src, np.float64); ax = lens.c - src; dc = float(np.linalg.norm(ax)); ax = ax / dc
    t_, b_ = onb(ax[None]); u, v = t_[0], b_[0]
    rows = []
    for fr in fracs:
        rho = fr * 0.01 * LB.R_AP
        ph = 2 * math.pi * (np.arange(naz) + 0.5) / naz
        D = lens.c + rho * (np.cos(ph)[:, None] * u + np.sin(ph)[:, None] * v) - src
        D /= np.linalg.norm(D, axis=1, keepdims=True)
        O = np.repeat(src[None], naz, 0)
        hit, t, f = lens.enter(O, D)
        if not hit.all():
            raise RuntimeError('paraxial ray missed the lens')
        tr = trace_lens(lens, O + t[:, None] * D, D, f, None)
        if not (tr['status'] == 1).all():
            raise RuntimeError('paraxial ray did not leave the lens')
        x, rms = lsq_point(tr['xp'], tr['xd'])
        s = float((x - lens.c) @ ax)
        rows.append({'rho_m': rho, 'focus_xyz': x.tolist(), 'axial_from_centre_m': s,
                     'offset_from_axis_line_m': float(np.linalg.norm(x - lens.c - s * ax)), 'rms_ray_distance_m': rms})
    r2 = np.array([r['rho_m'] for r in rows]) ** 2
    s0 = float(np.linalg.lstsq(np.stack([np.ones_like(r2), r2], 1), np.array([r['axial_from_centre_m'] for r in rows]), rcond=None)[0][0])
    return {'axis_dir': ax.tolist(), 'source_dist_m': dc, 'rings': rows, 'axial_from_centre_limit_m': s0,
            'image_xyz_limit': (lens.c + s0 * ax).tolist()}


def point_spot(lens, src, n, rng, foot):
    """Isotropic point source at src filling the lens (directions uniform in solid angle over the cone tangent to the lens's bounding
    sphere; rays that miss the lens are discarded). Refraction-only chains (TIR followed). Floor (y = 0) spot statistics."""
    src = np.asarray(src, np.float64); ax = lens.c - src; dc = float(np.linalg.norm(ax)); ax = ax / dc
    t_, b_ = onb(ax[None]); u, v = t_[0], b_[0]
    cmax = math.sqrt(max(0.0, 1 - (lens.rb / dc) ** 2))
    ct = 1 - rng.random(n) * (1 - cmax); stt = np.sqrt(np.maximum(0, 1 - ct * ct)); ph = 2 * math.pi * rng.random(n)
    D = ct[:, None] * ax + stt[:, None] * (np.cos(ph)[:, None] * u + np.sin(ph)[:, None] * v)
    O = np.repeat(src[None], n, 0)
    hit, t, f = lens.enter(O, D)
    tr = trace_lens(lens, O[hit] + t[hit, None] * D[hit], D[hit], f[hit], None)
    ok = (tr['status'] == 1) & (tr['xd'][:, 1] < 0)
    xp, xd = tr['xp'][ok], tr['xd'][ok]
    tf = -xp[:, 1] / xd[:, 1]
    xz = np.stack([xp[:, 0] + tf * xd[:, 0], xp[:, 2] + tf * xd[:, 2]], 1)
    cen = xz.mean(0); dist = np.hypot(*(xz - cen).T); dfoot = np.hypot(*(xz - foot).T)
    return {'rays_hitting_lens': int(hit.sum()), 'rays_reaching_floor_frac': float(ok.mean()),
            'rays_exceeding_or_lost': int(np.count_nonzero(tr['status'] != 1)), 'rays_with_tir_frac': float(tr['tir'].mean()),
            'centroid_xz': cen.tolist(), 'centroid_dist_from_foot_m': float(np.hypot(*(cen - foot))),
            'r50_m': float(np.quantile(dist, 0.5)), 'r80_m': float(np.quantile(dist, 0.8)),
            'r80_about_foot_m': float(np.quantile(dfoot, 0.8)), 'rms_radius_m': float(np.sqrt((dist ** 2).mean()))}


# ------------------------------------------------------------------------------------------------ self-tests
def _unit(rng, n):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def selftests(pose_c, ior_run, n_energy, ss_tests, ss_energy, grid, foot, nol, chunk):
    """Fresnel, Snell, emission, geometry, index-matched energy, paraxial-vs-lensmaker (asserted). Returns a dict of results."""
    rng = np.random.default_rng(ss_tests)
    T = {}

    def check(name, ok, **vals):
        T[name] = {'pass': bool(ok), **vals}
        print(f"[selftest] {name}: {'PASS' if ok else 'FAIL'}  " + ', '.join(f'{k}={v:.3g}' if isinstance(v, float) else f'{k}={v}'
                                                                     for k, v in vals.items()), flush=True)
        assert ok, f'self-test failed: {name} {vals}'

    n = 1.5
    # Fresnel: normal incidence from both sides, trigonometric form, reciprocity, TIR, index matched
    exp = ((n - 1) / (n + 1)) ** 2
    f_out = float(fresnel(np.array([1.0]), n)[0][0]); f_in = float(fresnel(np.array([1.0]), 1 / n)[0][0])
    check('fresnel_normal_incidence', abs(f_out - exp) < 1e-15 and abs(f_in - exp) < 1e-15 and abs(exp - 0.04) < 1e-15,
          F_outside=f_out, F_inside=f_in, expected=exp)
    th = rng.uniform(1e-3, math.pi / 2 - 1e-6, 200000)
    err, tir_ok = 0.0, True
    for eta in (n, 1 / n):
        F, _ = fresnel(np.cos(th), eta)
        st = np.sin(th) / eta; ok = st < 1
        ti, tt = th[ok], np.arcsin(st[ok])
        rs = -np.sin(ti - tt) / np.sin(ti + tt); rp = np.tan(ti - tt) / np.tan(ti + tt)
        err = max(err, float(np.abs(F[ok] - 0.5 * (rs * rs + rp * rp)).max()))
        tir_ok &= bool(np.all(F[~ok] == 1.0)) and (eta > 1 or (~ok).any())
    tt = np.arcsin(np.sin(th) / n)
    rec = float(np.abs(fresnel(np.cos(th), n)[0] - fresnel(np.cos(tt), 1 / n)[0]).max())   # ~1e-10 near grazing: cos rounding
    matched = float(np.abs(fresnel(np.cos(th), 1.0)[0]).max())
    check('fresnel_exact_forms', err < 1e-10 and tir_ok and rec < 1e-9 and matched == 0.0,
          max_err_vs_trig_form=err, tir_F_is_1=tir_ok, max_reciprocity_err=rec, max_F_index_matched=matched)

    # Snell / reflection on random rays (both sides)
    m = 200000
    D = _unit(rng, m); N = _unit(rng, m); inside = rng.random(m) < 0.5
    N[(np.einsum('ij,ij->i', D, N) > 0) != inside] *= -1                      # outward normal consistent with the side
    W, _, tir, _, cd = scatter(D, N, inside, n, None)
    n1 = np.where(inside, n, 1.0); n2 = np.where(inside, 1.0, n)
    sin_i = np.linalg.norm(np.cross(D, N), axis=1); sin_t = np.linalg.norm(np.cross(W, N), axis=1)
    tr_ = ~tir
    snell = float(np.abs(n1 * sin_i - n2 * sin_t)[tr_].max())
    copl = float(np.abs(np.einsum('ij,ij->i', np.cross(D, N), W)).max())
    side = bool(np.all(np.sign(np.einsum('ij,ij->i', W, N))[tr_] == np.sign(cd)[tr_]))
    amb = np.abs(n1 * sin_i - n2) < 1e-12
    tir_rule = bool(np.array_equal(tir[~amb], (n1 * sin_i > n2)[~amb]))
    unit = float(np.abs(np.linalg.norm(W, axis=1) - 1).max())
    Wr, refl_r, _, _, _ = scatter(D, N, inside, n, np.zeros(m))
    rlaw = float(np.abs(np.einsum('ij,ij->i', Wr, N) + cd).max())
    rcopl = float(np.abs(np.einsum('ij,ij->i', np.cross(D, N), Wr)).max())
    check('snell_random_rays', snell < 1e-10 and copl < 1e-12 and side and tir_rule and unit < 1e-14 and bool(refl_r.all())
          and rlaw < 1e-14 and rcopl < 1e-12, max_n1sin1_minus_n2sin2=snell, max_coplanarity=copl, refracted_side_ok=side,
          tir_rule_ok=tir_rule, tir_frac=float(tir.mean()), max_unit_err=unit, max_reflection_law_err=rlaw)

    # emission: uniform sphere points, cosine directions, orthonormal frames
    ne = 1 << 20
    o, d = emit(rng, ne)
    nrm = (o - LIGHT_C) / LIGHT_R
    cs = np.einsum('ij,ij->i', d, nrm)
    t_, b_ = onb(nrm)
    orth = float(max(np.abs(np.einsum('ij,ij->i', t_, nrm)).max(), np.abs(np.einsum('ij,ij->i', b_, nrm)).max(),
                     np.abs(np.einsum('ij,ij->i', t_, b_)).max(), np.abs(np.linalg.norm(t_, axis=1) - 1).max()))
    z_cos = (cs.mean() - 2 / 3) / math.sqrt(1 / 18 / ne)
    z_down = (np.mean(d[:, 1] < 0) - 0.5) / math.sqrt(0.25 / ne)
    check('emission', np.abs(np.linalg.norm(nrm, axis=1) - 1).max() < 1e-12 and cs.min() >= 0 and abs(z_cos) < 4 and abs(z_down) < 4
          and orth < 1e-12 and float(np.abs(nrm.mean(0)).max()) < 4 * math.sqrt(1 / 3 / ne), mean_cos=float(cs.mean()), z_mean_cos=float(z_cos),
          z_down_half=float(z_down), max_frame_err=orth)

    # geometry: entry / exit points on the declared faces (both caps and the rim), chords, misses, Monte Carlo volume
    L = Lens(pose_c, n)
    m = 100000
    src = L.c + _unit(rng, m)
    D = L.c + (rng.random((m, 3)) * 2 - 1) * np.array([LB.R_AP, LB.HALF, LB.R_AP]) * 1.05 - src
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    hit, t_in, f_in = L.enter(src, D)
    _, hi = L.bounds(src, D)
    t_out = hi.min(1)
    P = src[hit] + t_in[hit, None] * D[hit]
    res_in = float(L.face_residual(P, f_in[hit]).max())
    t2, f2 = L.leave(P, D[hit])
    Q = P + t2[:, None] * D[hit]
    res_out = float(L.face_residual(Q, f2).max())
    long_ = (t_out[hit] - t_in[hit]) > 1e-6
    chord = float(np.abs(t_in[hit] + t2 - t_out[hit])[long_].max())
    mid_in = bool(L.inside(src[hit][long_] + (0.5 * (t_in[hit] + t_out[hit]))[long_, None] * D[hit][long_]).all())
    q = src - L.c; b = np.einsum('ij,ij->i', q, D); disc = b * b - (np.einsum('ij,ij->i', q, q) - L.rb ** 2)
    nm = ~hit & (disc > 0)
    s = np.sqrt(disc[nm]); ta = -b[nm] - s; tb = -b[nm] + s
    ts = ta[:, None] + (tb - ta)[:, None] * np.linspace(0, 1, 65)[None]
    pts = src[nm][:, None, :] + ts[..., None] * D[nm][:, None, :]
    miss_ok = not L.inside(pts.reshape(-1, 3), tol=1e-9).any()
    faces_in = np.bincount(f_in[hit], minlength=3).tolist(); faces_out = np.bincount(f2, minlength=3).tolist()
    nv = 1 << 21
    box = np.array([LB.R_AP, LB.HALF, LB.R_AP])
    pv = float(L.inside(L.c + (rng.random((nv, 3)) * 2 - 1) * box).mean())
    vbox = 8 * float(box.prod())
    vol_an = 2 * math.pi * LB.SAG ** 2 * (3 * LB.R_CURV - LB.SAG) / 3 + math.pi * LB.R_AP ** 2 * LB.EDGE
    z_vol = (pv * vbox - vol_an) / (math.sqrt(pv * (1 - pv) / nv) * vbox)
    edge_err = float(max(abs(np.linalg.norm(LB.cap_centres(L.c)[0] - (L.c + [LB.R_AP, LB.EDGE / 2, 0])) - LB.R_CURV),
                         abs(np.linalg.norm(LB.cap_centres(L.c)[1] - (L.c + [LB.R_AP, -LB.EDGE / 2, 0])) - LB.R_CURV),
                         abs((L.ct[1] + LB.R_CURV) - (L.c[1] + LB.HALF))))
    check('geometry', res_in < 1e-9 and res_out < 1e-9 and chord < 1e-9 and mid_in and miss_ok and min(faces_in) > 0
          and min(faces_out) > 0 and abs(z_vol) < 4 and edge_err < 1e-12,
          max_entry_face_residual_m=res_in, max_exit_face_residual_m=res_out, max_chord_err_m=chord, chord_midpoints_inside=mid_in,
          near_misses_never_inside=miss_ok, entry_faces_top_bottom_rim=faces_in, exit_faces_top_bottom_rim=faces_out,
          volume_mc_m3=pv * vbox, volume_analytic_m3=vol_an, z_volume=float(z_vol), cap_edge_and_vertex_err_m=edge_err)

    # energy: index-matched lens (IOR 1.0) reproduces the analytic no-lens floor exactly
    L1 = Lens(pose_c, 1.0)
    rep = run_replica(L1, n_energy, ss_energy, grid, foot, chunk)
    w = rep['w']; A = grid['cell'] ** 2; ng = grid['ng']
    K = int(rep['cnt_d'].sum() + rep['cnt_o'].sum())
    p_mc, p_an = K * w, float(nol.sum() * A)
    sig = w * math.sqrt(K * (1 - K / n_energy))
    z = (p_mc - p_an) / sig
    blk = ng // 10
    O_b = (rep['cnt_d'] + rep['cnt_o']).reshape(10, blk, 10, blk).sum((1, 3)).astype(np.float64)
    E_b = (nol * A / w).reshape(10, blk, 10, blk).sum((1, 3))
    chi2 = float(((O_b - E_b) ** 2 / E_b).sum() / 100)
    c = rep['counts']
    two = int(rep['hist'][2]) == c['lens'] and int(rep['hist'].sum()) == c['lens']
    check('energy_index_matched', abs(z) <= 3 and chi2 < 2 and rep['dev_max'] < 1e-9 and two and c['obj_up'] == 0
          and c['exceeded'] == 0 and c['lost'] == 0 and c['obj_floor'] == c['lens'],
          window_power_mc_W=p_mc, window_power_analytic_W=p_an, rel_diff=(p_mc - p_an) / p_an, z_pooled=float(z),
          block_chi2_per_dof=chi2, max_landing_dev_vs_straight_m=rep['dev_max'], lens_photons=c['lens'], all_two_interactions=two)

    # paraxial trace of an on-axis source at the light height vs the thick-lens formula
    ior_p = ior_run if ior_run != 1.0 else n
    Lp = Lens(pose_c, ior_p)
    srcp = np.array([Lp.c[0], LIGHT_C[1], Lp.c[2]])
    pr = paraxial(Lp, srcp)
    tl = thick_lens(ior_p, pr['source_dist_m'])
    dpar = pr['axial_from_centre_limit_m'] - tl['image_from_centre_m']
    check('paraxial_vs_lensmaker', abs(dpar) < 1e-6 and max(r['offset_from_axis_line_m'] for r in pr['rings']) < 1e-9,
          ior=ior_p, traced_image_from_centre_m=pr['axial_from_centre_limit_m'], formula_image_from_centre_m=tl['image_from_centre_m'],
          diff_m=float(dpar))
    return T


# ------------------------------------------------------------------------------------------------ fixture cross-check, CLI
def fixture_consistency():
    """Cross-check the light and ROI constants used here against the WL119A / WL119B fixture modules (numpy only) when importable."""
    try:
        d01 = str(HERE.parent / 'ecro_d01')
        if d01 not in sys.path:
            sys.path.append(d01)
        import common_d01 as C0
        import common_b as CB
    except Exception as e:  # noqa: BLE001  (e.g. a copy without the sibling WL119A directory)
        return {'checked': False, 'reason': f'{type(e).__name__}: {e}'}
    rows = {'light_centre': (C0.FIX_LIGHT['pos'], LIGHT_C), 'light_radius': (C0.R_LIGHT, LIGHT_R),
            'light_radiance': (C0.FIX_LIGHT['L'], [LIGHT_L] * 3), 'focal_r': (CB.FOCAL_R, FOCAL_R), 'annulus_r': (CB.ANNULUS_R, ANNULUS_R),
            'LZ_centre': (CB.FIX['LZ']['object']['c'], LB.LENS_C), 'LZ_moved_centre': (CB.FIX['LZ_moved']['object']['c'], LB.LENS_C_MOVED),
            'LZ_light': (CB.FIX['LZ']['lights'][0]['pos'], LIGHT_C), 'LZ_moved_light': (CB.FIX['LZ_moved']['lights'][0]['pos'], LIGHT_C),
            'ior_diel': (CB.IOR['diel'], 1.5), 'ior_match': (CB.IOR['match'], 1.0)}
    items = {k: {'fixture': np.asarray(a, np.float64).tolist(), 'here': np.asarray(b, np.float64).tolist(),
                 'equal': bool(np.array_equal(np.asarray(a, np.float64), np.asarray(b, np.float64)))} for k, (a, b) in rows.items()}
    return {'checked': True, 'all_equal': all(v['equal'] for v in items.values()), 'items': items}


def _count(s):
    """Positive integer from '4194304', '2**22', '1<<22' or '4e6'."""
    t = str(s).replace(' ', '')
    try:
        if '**' in t:
            a, b = t.split('**'); v = int(a) ** int(b)
        elif '<<' in t:
            a, b = t.split('<<'); v = int(a) << int(b)
        else:
            v = int(float(t))
    except ValueError as e:
        raise argparse.ArgumentTypeError(f'not a count: {s!r}') from e
    if v <= 0:
        raise argparse.ArgumentTypeError(f'must be positive: {s!r}')
    return v


def _clean(x):
    """JSON-safe copy: numpy scalars / arrays to Python, non-finite floats to None."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    return x


def main(argv=None):
    ap = argparse.ArgumentParser(description='WL119B independent exact-geometry lens qualification (numpy only).')
    ap.add_argument('out', help='output JSON path; the mean maps go to the same path with suffix .npz')
    ap.add_argument('--n', type=_count, default=1 << 22, help='photons per replica (default 2**22; a server run may use more)')
    ap.add_argument('--reps', type=int, default=4, help='independent replicas (default 4)')
    ap.add_argument('--pose', choices=sorted(POSES), default='LZ')
    ap.add_argument('--ior', type=float, default=1.5, help='lens IOR (1.5 glass; 1.0 = index-matched control)')
    ap.add_argument('--seed', type=int, default=1192001, help='base seed of the numpy SeedSequence')
    ap.add_argument('--selftest-n', type=_count, default=1 << 22, help='photons of the index-matched energy self-test')
    ap.add_argument('--spot-n', type=_count, default=1 << 20, help='point-source rays for the floor spot')
    ap.add_argument('--chunk', type=_count, default=1 << 20, help='photons per vectorised chunk')
    a = ap.parse_args(argv)
    if a.reps < 1:
        ap.error('--reps must be >= 1')
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); tim = {}

    cons = fixture_consistency()
    if cons['checked'] and not cons['all_equal']:
        raise SystemExit('fixture constants differ from common_d01 / common_b: ' +
                         json.dumps({k: v for k, v in cons['items'].items() if not v['equal']}))
    print(f"[fixture] constants vs common_d01 / common_b: {'equal' if cons['checked'] else 'NOT CHECKED (' + cons['reason'] + ')'}")
    pose_c = np.asarray(POSES[a.pose], np.float64)
    grid = grid_def(); foot = chief_foot(pose_c); nol = nolens_map(grid)
    ss_rep = np.random.SeedSequence(a.seed).spawn(a.reps)
    ss_aux = np.random.SeedSequence([a.seed, 7]).spawn(3)               # self-tests, energy self-test, point-source spot

    # analytic no-lens field checks (not stochastic)
    h = LIGHT_C[1]
    p_c = nolens_disc_power(LIGHT_C[[0, 2]], ANNULUS_R)
    p_c_exact = math.pi * LIGHT_L * LIGHT_R ** 2 * 2 * math.pi * (1 - h / math.hypot(h, ANNULUS_R))
    cov = disc_coverage(grid, LIGHT_C[[0, 2]], ANNULUS_R)
    p_c_map = float((nol * cov).sum() * grid['cell'] ** 2)
    assert abs(p_c / p_c_exact - 1) < 1e-12 and abs(p_c_map / p_c_exact - 1) < 1e-4, (p_c, p_c_exact, p_c_map)
    print(f'[selftest] nolens_analytic: PASS  disc_quadrature_rel_err={p_c / p_c_exact - 1:.2e}, map_coverage_rel_err={p_c_map / p_c_exact - 1:.2e}')

    tests = selftests(pose_c, a.ior, a.selftest_n, ss_aux[0], ss_aux[1], grid, foot, nol, a.chunk)
    tests['nolens_analytic'] = {'pass': True, 'disc_quadrature_rel_err': p_c / p_c_exact - 1, 'map_coverage_rel_err': p_c_map / p_c_exact - 1}
    tim['selftests_s'] = time.time() - t0

    lens = Lens(pose_c, a.ior)
    A = grid['cell'] ** 2; ng = grid['ng']
    reps, rows_map, rows_ph, rows_cnt = [], [], [], []
    sum_d = np.zeros(ng * ng, np.int64); sum_o = np.zeros(ng * ng, np.int64)
    hist = np.zeros(MAX_INT + 1, np.int64)
    tot = dict.fromkeys(('lens', 'exceeded', 'lost', 'interactions', 'side_mismatch'), 0)
    for k in range(a.reps):
        t1 = time.time()
        r = run_replica(lens, a.n, ss_rep[k], grid, foot, a.chunk)
        w, c = r['w'], r['counts']
        inc = c['lens'] * w
        mm = map_metrics(r['cnt_d'].reshape(ng, ng) * w / A, r['cnt_o'].reshape(ng, ng) * w / A, grid, foot, inc, nol)
        pm = photon_metrics(r['keep_o'], r['keep_d'], w, foot, grid, inc)
        fr = {'incident_W': inc, 'incident_frac_of_emitted': c['lens'] / c['emitted'], 'first_reflect_frac': c['first_refl'] / c['lens'],
              'obj_up_frac': c['obj_up'] / c['lens'], 'tir_photon_frac': c['tir'] / c['lens'], 'exceeded_frac': c['exceeded'] / c['lens'],
              'mean_interactions': c['interactions'] / c['lens'], 'rim_first_contact_frac': r['first_face']['rim'] / c['lens']}
        assert c['lens'] == c['obj_floor'] + c['obj_up'] + c['exceeded'] + c['lost'], c     # every lens photon is accounted for
        reps.append({'replica': k, 'spawn_key': list(ss_rep[k].spawn_key), 'counts': c, 'first_face': r['first_face'],
                     'map': mm, 'photon': pm, 'fractions': fr})
        rows_map.append(mm); rows_ph.append(pm); rows_cnt.append(fr)
        sum_d += r['cnt_d']; sum_o += r['cnt_o']; hist += r['hist']
        for key in tot:
            tot[key] += c[key]
        print(f"[replica {k}] {time.time() - t1:.1f}s  lens photons {c['lens']}  through-lens frac {pm['through_lens_frac_of_incident']:.4f}  "
              f"r50 {mm['r50']:.4f}  conc {mm['concentration']:.3f}  annulus deficit {pm['annulus_deficit_frac']:.4f}", flush=True)
    tim['replicas_s'] = time.time() - t0 - tim['selftests_s']

    # every photon that enters leaves or exceeds MAX_INT interactions; exceeded < 1e-4 of the entering photons, none lost
    exc = tot['exceeded'] / tot['lens']
    ok = tot['lost'] == 0 and exc < 1e-4 and tot['side_mismatch'] <= 1e-6 * tot['interactions']
    tests['interaction_cap'] = {'pass': ok, 'entering': tot['lens'], 'exceeded': tot['exceeded'], 'exceeded_frac': exc, 'lost': tot['lost'],
                                'side_mismatch': tot['side_mismatch'], 'interactions': tot['interactions']}
    print(f"[selftest] interaction_cap: {'PASS' if ok else 'FAIL'}  entering={tot['lens']}, exceeded={tot['exceeded']} ({exc:.2e}), "
          f"lost={tot['lost']}, side_mismatch={tot['side_mismatch']}")
    assert ok, tests['interaction_cap']

    w = FLUX_TOTAL / a.n
    direct = (sum_d / a.reps).reshape(ng, ng) * w / A; obj = (sum_o / a.reps).reshape(ng, ng) * w / A
    mean_inc = float(np.mean([r['fractions']['incident_W'] for r in reps]))
    mean_map = map_metrics(direct, obj, grid, foot, mean_inc, nol)

    # point-source optics (actual pose; the lens axis is +y, the axis line is source -> lens centre)
    t2 = time.time()
    ps = {'source_xyz': LIGHT_C.tolist()}
    if a.ior != 1.0:
        par = paraxial(lens, LIGHT_C)
        ax = np.array(par['axis_dir'])
        ps.update({'oblique_angle_deg': float(math.degrees(math.acos(min(1.0, abs(ax[1]))))), 'paraxial': par,
                   'thick_lens_on_axis_same_distance': thick_lens(a.ior, par['source_dist_m']),
                   'paraxial_image_y_m': par['image_xyz_limit'][1],
                   'paraxial_image_from_lens_centre_m': par['axial_from_centre_limit_m'],
                   'paraxial_image_from_back_vertex_m': par['axial_from_centre_limit_m'] - LB.HALF,
                   'spot_floor': point_spot(lens, LIGHT_C, a.spot_n, np.random.default_rng(ss_aux[2]), foot)})
    else:
        ps['note'] = 'index-matched lens: no focus'
    tim['point_source_s'] = time.time() - t2
    tim['total_s'] = time.time() - t0

    res = {'script': Path(__file__).name, 'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'argv': sys.argv[1:] if argv is None else list(argv),
           'numpy': np.__version__,
           'config': {'pose': a.pose, 'lens_centre': pose_c.tolist(), 'ior': a.ior, 'n_per_replica': a.n, 'reps': a.reps, 'seed': a.seed,
                      'selftest_n': a.selftest_n, 'spot_n': a.spot_n, 'chunk': a.chunk, 'max_interactions': MAX_INT,
                      'light': {'centre': LIGHT_C.tolist(), 'radius': LIGHT_R, 'radiance': LIGHT_L, 'flux_total_W': FLUX_TOTAL},
                      'lens': {'R_CURV': LB.R_CURV, 'R_AP': LB.R_AP, 'EDGE': LB.EDGE, 'SAG': LB.SAG, 'HALF': LB.HALF,
                               'centre_thickness': 2 * LB.HALF, 'cap_centres': [v.tolist() for v in LB.cap_centres(pose_c)]},
                      'grid': grid, 'FOCAL_R': FOCAL_R, 'ANNULUS_R': ANNULUS_R, 'R_KEEP': R_KEEP,
                      'chief_ray_foot_xz': foot.tolist(), 'photon_flux_W': w},
           'fixture_consistency': cons, 'selftests': tests,
           'nolens': {'window_power_W': float(nol.sum() * A), 'foot_irradiance_W_m2': math.pi * LIGHT_L * LIGHT_R ** 2 * h /
                      (h * h + float(np.sum((foot - LIGHT_C[[0, 2]]) ** 2))) ** 1.5,
                      'annulus_power_exact_W': nolens_disc_power(foot, ANNULUS_R) - nolens_disc_power(foot, FOCAL_R)},
           'summary': {'map': summarize(rows_map), 'photon': summarize(rows_ph), 'fractions': summarize(rows_cnt)},
           'mean_map_metrics': mean_map,
           'interaction_hist_leavers': {str(i): int(v) for i, v in enumerate(hist) if v},
           'point_source': ps, 'replicas': reps, 'timing_s': tim,
           'notes': ["map metrics: computed from the 5 mm window maps (cells uniform; the window is centred at LENS_C for both poses, so the "
                     "LZ_moved annulus is partly outside it, see annulus_window_coverage); photon metrics: exact photon floor positions, "
                     "through-lens power and annulus unclipped (infinite floor), centroid / r50 / r80 from the in-window object photons",
                     "concentration = (object + direct) power in the r50 disc about the object centroid / analytic no-lens power in that disc",
                     "point_source.paraxial: ring pencils (<= 1 % of R_AP) about the axis line source -> lens centre; for LZ_moved the "
                     "source is off the lens axis (oblique pencil): its focus is the least-squares crossing; the thick-lens entry is the "
                     "on-axis formula at the same source distance"]}
    out.write_text(json.dumps(_clean(res), indent=1, allow_nan=False), encoding='utf8')
    meta = {'pose': a.pose, 'ior': a.ior, 'n_per_replica': a.n, 'reps': a.reps, 'seed': a.seed, 'chief_ray_foot_xz': foot.tolist(),
            'units': 'W/m^2 cell-average irradiance, [iz, ix]', 'source': Path(__file__).name}
    np.savez(out.with_suffix('.npz'), direct=direct, object=obj, nolens=nol, grid=json.dumps(grid), meta=json.dumps(meta))

    S = res['summary']
    f = lambda grp, k, p=4: f"{S[grp][k]['mean']:.{p}f} +- {(S[grp][k]['std'] or 0):.{p}f}"  # noqa: E731
    print(f'\n== {a.pose} (IOR {a.ior}), N = {a.n} x {a.reps} replicas, {tim["total_s"]:.1f} s ==')
    print(f"incident on lens       {f('fractions', 'incident_W')} W  (of emitted {f('fractions', 'incident_frac_of_emitted', 5)})")
    print(f"through-lens power     map {f('map', 'through_lens_power_W')} W, frac {f('map', 'through_lens_frac_of_incident')};  "
          f"photon (all floor) {f('photon', 'through_lens_power_W')} W, frac {f('photon', 'through_lens_frac_of_incident')}")
    print(f"centroid (x, z)        map ({f('map', 'centroid_x')}, {f('map', 'centroid_z')});  photon ({f('photon', 'centroid_x')}, "
          f"{f('photon', 'centroid_z')});  chief-ray foot ({foot[0]:.4f}, {foot[1]:.4f})")
    print(f"r50 / r80              map {f('map', 'r50')} / {f('map', 'r80')};  photon {f('photon', 'r50')} / {f('photon', 'r80')}")
    print(f"concentration          map {f('map', 'concentration', 3)};  photon {f('photon', 'concentration', 3)}")
    print(f"annulus deficit        map {f('map', 'annulus_deficit_W')} W ({f('map', 'annulus_deficit_frac')}, window coverage "
          f"{S['map']['annulus_window_coverage']['mean']:.4f});  photon {f('photon', 'annulus_deficit_W')} W ({f('photon', 'annulus_deficit_frac')})")
    if a.ior != 1.0:
        tl = ps['thick_lens_on_axis_same_distance']; sp = ps['spot_floor']
        print(f"point source           paraxial image y = {ps['paraxial_image_y_m']:.5f} m ({ps['paraxial_image_from_lens_centre_m']:.5f} m from "
              f"the lens centre along the axis line); thick-lens f = {tl['f_eff_m']:.5f} m, on-axis formula image from centre "
              f"{tl['image_from_centre_m']:.5f} m; spot at y=0: r80 {sp['r80_m']:.4f} m, r50 {sp['r50_m']:.4f} m")
    print(f'wrote {out} and {out.with_suffix(".npz")}')


if __name__ == '__main__':
    main()
