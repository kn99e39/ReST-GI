"""WL132 LR3 scene backend (IFACE132 'Scene backend API'; new stack: rest_rt117_venv + env117 -> Mitsuba 3.9.1 / Dr.Jit 1.5).

The native LR3 path is the WL114A / WL114C / WL117 one, unchanged and imported read-only:
  scene     ~/TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml, loaded with optimize=False on Mitsuba >= 3.7
            (rt117_lr3.py:52-55: keeps the 25 XML shapes whose order defines the patch ids);
  carrier   mesh102.MeshGeom via pt114a.Ctx (N = 8,051), relation / rows from results/ecro_lr3_114a/primary/data/geometry.npz;
  generator model86.ECRO (via core132.ECROH2), checkpoint results/ecro_lr3_114c/server/VDEN/F_10202/model.pt.

What this module adds (plan sections 4.2, 5, 6, 7; IFACE132):
  chart(basis)     core132.Chart: tangent-frame box of the patch's own surface (area-uniform pt114a.patch_point samples PLUS the
                   exact piece vertices of the patch, so the box is the exact box of the patch geometry, see DEVIATIONS), node masses
                   from an independent seeded area-uniform set (>= 256 per patch).
  relation(basis)  native state rays recomputed with the stored u_state offsets (statements of pt114a.Ctx.state_rays, plus the hit
                   point and -w in the hit patch frame), hit / dbin verified against geometry.npz, functional records
                   hr = h~_s(chart(origin)) / m_s (receiver), hs = h_s(chart(hit)) (sender), ga = angular hats of -w (hit frame).
  source(lights)   native s (statements of pt114a.Ctx.source / _source_points, same seeds) and sigma from the SAME source points:
                   sigma_s = sum_points e * h~_s(chart(p)) / m_s / (PSRC [* m]); sum_s m_s sigma_s == s exactly up to rounding.
  sidecar          pointwise probe samples of the f2 column (statements of pt114a.Ctx.field_components / trace 'probe').
  frame(...)       integrated camera record: EMIT (new), E1, E2 (statements of pt114a.Ctx.trace 'ecro', kmax 2), HIGH read at x2:
                   native scalar table, scalar split tables, or the functional H2 outgoing b(x2, w = x2 -> x1) + broadcast tail.
  native_parity()  rt117_lr3.LR3 B1 (historical path, unchanged) vs the integrated scalar path.

Effective deposit hats h~ (exact identity): h~_s = h_s 1[m_s > 0] / sum_{s'} h_s' 1[m_s' > 0]. With node masses from a finite
area-uniform sample a node can carry m_s = 0 (its hat support misses the patch surface, e.g. the far corner of a triangular patch's
box); h_s / m_s is then undefined. h~ equals h wherever no zero-mass node carries weight (measure ~0 on the surface; the leakage
is measured and reported) and makes sum_s m_s (h~_s / m_s) == 1 exactly, so sum_s m_s sigma_s == s and sum_s m_s e_s == E1 hold
for every point. Sender / camera / trainer evaluation use the raw hats h (core132 convention).

Probe depth: the sidecar traces pt114a.Ctx.trace in 'probe' mode with kmax = 2 instead of D - 1 = 5 (field_components) or K* - 1
(field_deep, which made the stored targets). Every lane has its own PCG32 stream, the f2 column is added at k = 2 and nothing after
k = 2 feeds it back, so the per-sample f2 value is unchanged (checked bitwise in the selftest: kmax 2 vs kmax 5 on the same lanes,
and the stored item f2 reproduced from the item's own seed).

EMIT (documented correction, plan 7.2): the native LR3 frame has no emitter term (pt114a.py:11). EMIT = emitter radiance at the
first camera hit (camera ray directly meets the area light), a separate component, never folded into LOW / HIGH.

  python lr3_132.py --selftest [--stages A,B,...]      -> results/int132/dev/lr3_132_selftest.json
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
os.environ.setdefault('RT117_MI_DIR', str(REPO / 'external' / 'mi39_dyn101'))
for d_ in ('ecro_rt117', 'ecro_lr3_114a', 'ecro86', 'ecro_lr3_102', 'ecro_lr3_114c'):
    sys.path.insert(0, str(EXP / d_))
sys.path.insert(0, str(HERE))
import env117 as E  # noqa: E402  (selects the Mitsuba build before anything imports mitsuba)
mi, dr = E.mi, E.dr
os.environ.pop('WL102_AREA_FLOOR', None)
import numpy as np  # noqa: E402
import pt114a as P  # noqa: E402
assert P.mi is mi, 'pt114a must use the env117 Mitsuba build'
import torch  # noqa: E402
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
import core132 as C  # noqa: E402
M86 = C.M86

F, U, I32, U64 = E.F, E.U, E.I32, E.U64
NB, K, KAPPA, PSRC = P.NB, P.K, P.KAPPA, P.PSRC
NZ, NPHI = C.NZ, C.NPHI
DEV = torch.device('cuda')
XML = os.environ.get('WL117_LR3_XML') or str(Path.home() / 'TransGI-Reproduction-data' / 'scenes' / 'living-room-3' / 'scene_transgi.xml')
DATA = REPO / 'results' / 'ecro_lr3_114a' / 'primary' / 'data'
CKPT = REPO / 'results' / 'ecro_lr3_114c' / 'server' / 'VDEN' / 'F_10202' / 'model.pt'
CKPT_SHA = '3efd1573908151f3704d7775ef662c5714468fb0a40f046e958296e493d758a4'
GEOM_NPZ_SHA = '03090930061ec7756ec192c6c7017dacced3bd21aea8cb944930fac19353f8a0'
OUT = REPO / 'results' / 'int132'
H2_BASIS = C.Basis(3, 3, 3, 3)
SPLIT_SEEDS = {'train': 102100, 'val': 102200, 'test': 102300}     # gen114a.SPLITS (copied; gen114a sha recorded)
SPLIT_SPP = {'train': 64, 'val': 128, 'test': 256}
INTENSITY = float(P.S.FX['light_intensity'])                      # gen114a.INTENSITY
SC_SEED_OFFSET = 7_000_000      # sidecar probe seed = item light seed + offset (item seeds 102.1e6..102.8e6 + 1279: no collision)
CHECK_SEED_OFFSET = 8_000_000   # independent contract-check seed
SOURCES = {k: EXP / v for k, v in {
    'pt114a': 'ecro_lr3_114a/pt114a.py', 'gen114a': 'ecro_lr3_114a/gen114a.py', 'mesh102': 'ecro_lr3_102/mesh102.py',
    'rt117_lr3': 'ecro_rt117/rt117_lr3.py', 'env117': 'ecro_rt117/env117.py', 'model86': 'ecro86/model86.py',
    'core132': 'ecro_int132/core132.py', 'lr3_132': 'ecro_int132/lr3_132.py'}.items()}


def code_sha():
    """LF-normalised sha256 of the code this backend runs or copies statements from (core132.sha256_file)."""
    return {k: C.sha256_file(p) for k, p in SOURCES.items() if p.exists()}


def now():
    return time.perf_counter()


def sync():
    dr.sync_thread(); torch.cuda.synchronize()


def within_bin(lx, ly, lz, bins):
    """Within-bin (tz, tp) of patch-frame direction components relative to a GIVEN bin (core132.bin_local convention; identical to
    bin_local when bin_local(lx, ly, lz) == bins; otherwise the coordinate of the stored bin, clamped, with phi wrap-around)."""
    iz = (bins // NPHI).to(lz.dtype); ip = (bins % NPHI).to(lz.dtype)
    fz = lz.clamp(0.0, 1.0 - 1e-7) * NZ
    fp = (torch.atan2(ly, lx) + math.pi) * (NPHI / (2 * math.pi))
    d = fp - ip
    d = torch.where(d > NPHI / 2, d - NPHI, torch.where(d < -NPHI / 2, d + NPHI, d))
    return (fz - iz).clamp(0, 1), d.clamp(0, 1)


def rel_l1(a, b):
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    return float((a - b).abs().sum() / b.abs().sum().clamp(min=1e-300))


def max_rel_floor(a, b, floor_frac=1e-6):
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    fl = floor_frac * float(b.abs().max())
    return float(((a - b).abs() / b.abs().clamp(min=max(fl, 1e-300))).max())


def qd(x, qs=(0, .01, .1, .5, .9, .99, 1)):
    x = np.asarray(x, np.float64).ravel()
    if x.size == 0:
        return {}
    return {f'q{q:g}': float(np.quantile(x, q)) for q in qs}


def gpu_mem():
    return {'torch_max_alloc_mib': torch.cuda.max_memory_allocated() / 2 ** 20, 'torch_max_reserved_mib': torch.cuda.max_memory_reserved() / 2 ** 20}


def rss_mib():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 20
    except Exception:                                        # noqa: BLE001
        return None


def item_light_seeds(item_path):
    """gen114a seeding of an item's lights: split_seed * 1000 + i * 10 + j (+ 500000 for the second half of val / test)."""
    p = Path(item_path)
    split, i = p.parent.name, int(p.stem[1:])
    return split, i, (lambda j: SPLIT_SEEDS[split] * 1000 + i * 10 + j)


class LR3Backend:
    """IFACE132 scene backend for Living Room 3 (static, glass removed, no optical domains)."""

    def __init__(self, config=None):
        cfg = dict(xml=XML, data=str(DATA), res=(640, 360), chart_seed=132101, holdout_seed=132102, mass_seed=132103, n_chart=256,
                   n_holdout=64, n_mass=1024, lane_chunk=1 << 20)
        cfg.update(config or {})
        self.cfg = cfg
        self.xml, self.data = cfg['xml'], Path(cfg['data'])
        self.kw = {'optimize': False} if tuple(int(x) for x in mi.__version__.split('.')[:2]) >= (3, 7) else {}
        self.res = tuple(cfg['res'])
        t = now()
        self.scene = P.load_scene(self.xml, self.res, **self.kw)
        self.ctx = P.Ctx(self.scene)
        self.T = {'init_s': now() - t}
        self.G = self.ctx.G
        self.N = self.ctx.N
        z = np.load(self.data / 'geometry.npz')
        self.npz = {k: z[k] for k in z.files}
        g = self.G
        self.geo_identity = {k: float(np.abs(np.asarray(a, np.float64) - self.npz[k]).max()) for k, a in
                             (('pc', g.PC), ('pn', g.PN), ('pt', g.PT), ('parea', g.PAREA))}
        self.geo_identity.update(pmat_equal=bool(np.array_equal(np.asarray(g.PMAT), self.npz['pmat'])),
                                 pobj_equal=bool(np.array_equal(g.POBJ, self.npz['pobj'])), pside_equal=bool(np.array_equal(g.PSIDE, self.npz['pside'])),
                                 N=int(self.N), shapes=len(self.ctx.meshes))
        self._ctx_res = {self.res: self.ctx}
        self._box = None
        self._charts = {}
        self._rel_ext = None
        self.last_source_rev = None
        self.ledger = C.Ledger()

    # ============================================================================================================ API basics
    def geostate(self, dev=DEV, relation='npz'):
        """model86-compatible GeoState (rt117_lr3.py:69-74 construction) with the stored (or recomputed) native relation."""
        g = self.G
        mt = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
        gs = M86.GeoState.__new__(M86.GeoState)
        gs.N = self.N
        gs.cen, gs.nrm, gs.tan, gs.area, gs.mat = mt(g.PC), mt(g.PN), mt(g.PT), mt(g.PAREA), mt(g.PMAT, torch.long)
        if relation == 'npz':
            hit, dbin = self.npz['hit'].astype(np.int64), self.npz['dbin'].astype(np.int64)
        else:
            ext = self.state_rays_ext()
            hit, dbin = ext['hit'].astype(np.int64), ext['dbin'].astype(np.int64)
        gs.hit = torch.as_tensor(hit, device=dev).view(self.N, K)
        gs.dbin = torch.as_tensor(dbin, device=dev).view(self.N, K)
        return gs

    def mat_rows(self):
        return torch.as_tensor(self.npz['rows'])

    def revision(self):
        if getattr(self, '_rev_static', None) is None:            # static scene: geometry / camera / xml hashed once
            g = self.G
            h = hashlib.sha256()
            for a in (g.PC, g.PN, g.PT, g.PB, g.PAREA, g.T_V0, g.T_E1, g.T_E2, g.T_CDF, self.npz['hit'], self.npz['dbin']):
                h.update(np.ascontiguousarray(a).tobytes())
            self._rev_static = {'geometry': h.hexdigest(), 'camera': hashlib.sha256(str(self.scene.sensors()[0]).encode()).hexdigest(),
                                'scene_xml_lf_sha256': C.sha256_file(self.xml), 'geometry_npz_sha256': GEOM_NPZ_SHA}
        return {**self._rev_static, 'source': self.last_source_rev, 'domain': 'none (LR3: no optical domains)'}

    # ============================================================================================================ sampling helpers
    def _patch_samples(self, n_per, seed):
        """Area-uniform points of every patch's own surface: pt114a.Ctx.patch_point(pid, a, b) with seeded uniform (a, b)
        (PCG32 lanes chunked exactly: lane i uses (seed + i, i)). -> pid [N * n_per] int64, p [N * n_per, 3] float64."""
        c = self.ctx; tot = self.N * n_per; ch = self.cfg['lane_chunk']
        pids, ps = [], []
        for a in range(0, tot, ch):
            m = min(ch, tot - a)
            lane = dr.arange(U, m) + a
            pid = lane // n_per
            rng = mi.PCG32(size=m, initstate=mi.UInt64(seed) + mi.UInt64(a), initseq=mi.UInt64(a))
            p, _, _ = c.patch_point(pid, rng.next_float32(), rng.next_float32())
            dr.eval(p, pid); dr.sync_thread()
            pids.append(np.asarray(pid).astype(np.int64)); ps.append(np.stack([np.asarray(p.x), np.asarray(p.y), np.asarray(p.z)], 1).astype(np.float64))
        dr.flush_malloc_cache()
        return np.concatenate(pids), np.concatenate(ps)

    def _piece_vertices(self):
        g = self.G
        pid = np.repeat(np.arange(self.N), g.P_TCNT)
        v = np.concatenate([g.T_V0, g.T_V0 + g.T_E1, g.T_V0 + g.T_E2])
        return np.concatenate([pid, pid, pid]), v

    # ============================================================================================================ chart
    def chart(self, basis=H2_BASIS):
        """core132.Chart (tangent-frame box projection) with node masses for `basis`. Box: area-uniform samples (n_chart per patch,
        chart_seed) PLUS the exact piece vertices of each patch (DEVIATION: the vertices make the box the exact box of the patch's
        own triangles; the samples alone under-cover, measured). Masses: independent area-uniform set (n_mass per patch, mass_seed)."""
        key = (basis.su, basis.sv)
        if key in self._charts:
            return self._charts[key]
        g = self.G
        st = {}
        if self._box is None:
            t0 = now()
            pid_c, p_c = self._patch_samples(self.cfg['n_chart'], self.cfg['chart_seed'])
            pid_v, p_v = self._piece_vertices()
            box_s = C.Chart.from_points(pid_c, p_c, g.PC, g.PT, g.PB, self.N)
            box = C.Chart.from_points(np.concatenate([pid_c, pid_v]), np.concatenate([p_c, p_v]), g.PC, g.PT, g.PB, self.N)
            pid_h, p_h = self._patch_samples(self.cfg['n_holdout'], self.cfg['holdout_seed'])
            cov = {}
            for nm, ch_ in (('samples_only_box', box_s), ('final_box', box)):
                u, v = ch_.uv(pid_h, p_h)
                out = (u < 0) | (u > 1) | (v < 0) | (v > 1)
                over = np.maximum.reduce([-u, u - 1, -v, v - 1, np.zeros_like(u)])
                cov[nm] = {'heldout_outside_frac': float(out.mean()), 'patches_with_outside': int(np.unique(pid_h[out]).size),
                           'max_overshoot_uv': float(over.max())}
            ext = box.hi - box.lo
            st['box'] = {'n_chart_per_patch': self.cfg['n_chart'], 'chart_seed': self.cfg['chart_seed'], 'piece_vertices': int(len(p_v)),
                         'n_holdout_per_patch': self.cfg['n_holdout'], 'holdout_seed': self.cfg['holdout_seed'], 'coverage': cov,
                         'extent_m': {'t': qd(ext[:, 0]), 'b': qd(ext[:, 1])}, 'degenerate_extent_lt_1e-6': int((ext.min(1) < 1e-6).sum()),
                         'box_area_over_patch_area': qd(ext[:, 0] * ext[:, 1] / g.PAREA),
                         'seconds': now() - t0}
            st['nonplanarity'] = self._nonplanarity(box)
            self._box = (box, st)
        box, st0 = self._box
        st = dict(st0)
        ch = C.Chart(box.cen, box.t, box.b, box.lo, box.hi, basis=basis)
        t0 = now()
        if getattr(self, '_mass_samples', None) is None:
            self._mass_samples = self._patch_samples(self.cfg['n_mass'], self.cfg['mass_seed'])
        pid_m, p_m = self._mass_samples
        ch.set_mass(pid_m, p_m, self.N)
        m = ch.mass
        st['mass'] = {'n_mass_per_patch': self.cfg['n_mass'], 'mass_seed': self.cfg['mass_seed'], 'sum_minus_1_max_abs': float(np.abs(m.sum(1) - 1).max()),
                      'zero_mass_nodes': int((m <= 0).sum()), 'patches_with_zero_mass_node': int((m <= 0).any(1).sum()),
                      'min_positive_mass': qd(np.where(m > 0, m, np.inf).min(1)), 'seconds': now() - t0}
        ch.stats = st
        self._charts[key] = ch
        return ch

    def _nonplanarity(self, box):
        g = self.G
        pid = np.repeat(np.arange(self.N), g.P_TCNT)
        cr = np.cross(g.T_E1, g.T_E2)
        area = 0.5 * np.linalg.norm(cr, axis=1)
        proj = 0.5 * (cr * g.PN[pid]).sum(1) * g.PSIDE[pid]       # back-side patches: frame n = -face normal (mesh102.frame)
        A = np.bincount(pid, weights=area, minlength=self.N)
        fold = np.bincount(pid, weights=area * (proj <= 0), minlength=self.N) / np.maximum(A, 1e-30)
        pr = np.bincount(pid, weights=np.abs(proj), minlength=self.N) / np.maximum(A, 1e-30)
        pv, v = self._piece_vertices()
        h = np.abs(((v - g.PC[pv]) * g.PN[pv]).sum(1))
        hmax = np.zeros(self.N); np.maximum.at(hmax, pv, h)
        diag = np.linalg.norm(box.hi - box.lo, axis=1)
        return {'max_normal_offset_m': qd(hmax), 'max_normal_offset_over_box_diag': qd(hmax / np.maximum(diag, 1e-12)),
                'patches_offset_gt_1cm': int((hmax > 0.01).sum()), 'projected_over_true_area': qd(pr),
                'patches_with_folded_pieces': int((fold > 0).sum()), 'folded_area_frac_of_scene': float((fold * A).sum() / A.sum()),
                'mean_cos_to_patch_normal': qd(g.PCOS),
                'note': 'pieces with projected area <= 0 on the patch tangent plane make the box projection non-injective there'}

    # ============================================================================================================ hats
    @staticmethod
    def raw_hats(chart, pid, p):
        """Effective hats h~_s(chart(p)) [M, S] (core132.Chart.hats: renormalised over active nodes, M_MIN rule; torch, device of p).
        (Name kept from the first draft; since the 2026-12-14 active-node rule these are h~, used for sender hats and readout.)"""
        u, v = chart.uv(pid, p)
        return chart.hats(pid, u, v)

    @staticmethod
    def deposit_weights(chart, pid, h):
        """h~_s / m~_s [M, S] from effective hats h (core132.Chart.deposit semantics), leakage (raw-hat weight lost on inactive
        nodes is folded into h~; reported 0 here) and the fallback mask (points whose raw hats touched only inactive nodes)."""
        m = torch.as_tensor(chart.mass, dtype=h.dtype, device=h.device)[pid]
        w = torch.where(m > 0, h / m.clamp(min=1e-300), torch.zeros_like(h))
        act = torch.as_tensor(chart.active, device=h.device)[pid]
        fb = (h * (~act)).sum(-1) > 0
        return w, torch.zeros(h.shape[0], dtype=h.dtype, device=h.device), fb

    # ============================================================================================================ relation
    def _state_prog_ext(self, ri):
        """pt114a.Ctx.state_rays statements (pt114a.py:430-450) + hit point si.p and -w in the hit patch frame (patch_bin's
        arguments, pt114a.py:165-169). Returns Dr.Jit arrays."""
        c = self.ctx
        pid = ri // K; k = ri % K
        ug = lambda j: dr.gather(F, c.US[j], ri)
        p, nn, (t, bv, n) = c.patch_point(pid, ug(0), ug(1))
        wl = c.dir_in_bin(k // KAPPA, ug(2), ug(3))
        w = t * wl.x + bv * wl.y + n * wl.z
        ok = dr.dot(w, nn) > 1e-3
        o = p + nn * 1e-4
        si = c.scene.ray_intersect(mi.Ray3f(o, w), ok)
        sid = c.shape_id(si)
        ph, bh = c.patch_bin(si, sid, -w)
        valid = ok & si.is_valid()
        hit = dr.select(valid & (ph >= 0), ph, I32(-1))
        th, bvh, nh = c.patch_frame(U(dr.maximum(ph, 0)))
        wm = -w
        return [hit, bh, o.x, o.y, o.z, si.p.x, si.p.y, si.p.z, dr.dot(wm, th), dr.dot(wm, bvh), dr.dot(wm, nh)]

    def state_rays_ext(self):
        if self._rel_ext is not None:
            return self._rel_ext
        t0 = now(); tot = self.N * K; ch = self.cfg['lane_chunk']
        cols = [[] for _ in range(11)]
        for a in range(0, tot, ch):
            m = min(ch, tot - a)
            out = self._state_prog_ext(dr.arange(U, m) + a)
            dr.eval(out); dr.sync_thread()
            for i, x in enumerate(out):
                cols[i].append(np.asarray(x))
        dr.flush_malloc_cache()
        c = [np.concatenate(x) for x in cols]
        self._rel_ext = {'hit': c[0].astype(np.int16), 'dbin': c[1].astype(np.uint8), 'o': np.stack(c[2:5], 1).astype(np.float32),
                         'phit': np.stack(c[5:8], 1).astype(np.float32), 'wl': np.stack(c[8:11], 1).astype(np.float32), 'seconds': now() - t0}
        return self._rel_ext

    def relation(self, basis=H2_BASIS, dev=DEV, kind='native', save=None, chunk=1 << 20):
        """core132.Relation (receiver-major, K = 512 native rays) with functional hr / hs / ga; domain all False (no optical domain in
        LR3). hit / dbin are the STORED geometry.npz values (checkpoint parity); the recomputed rays supply origins / hit points and
        are verified against them. save: path for train132.save_relation (None: no file)."""
        assert kind == 'native', 'LR3: only the native relation backend is implemented (dense: not built)'
        t_all = now()
        torch.cuda.reset_peak_memory_stats()
        rss0 = rss_mib()
        chart = self.chart(basis)
        ext = self.state_rays_ext()
        hit_n, dbin_n = self.npz['hit'].astype(np.int64), self.npz['dbin'].astype(np.int64)
        hit_r, dbin_r = ext['hit'].astype(np.int64), ext['dbin'].astype(np.int64)
        mism = (hit_r != hit_n) | ((hit_r >= 0) & (dbin_r != dbin_n))
        st = {'rays': int(hit_n.size), 'state_rays_s': ext['seconds'], 'mismatch_vs_npz_frac': float(mism.mean()), 'mismatch_count': int(mism.sum()),
              'hit_bitwise_equal': bool(np.array_equal(hit_r, hit_n)), 'dbin_bitwise_equal_on_hits': bool(np.array_equal(dbin_r[hit_n >= 0], dbin_n[hit_n >= 0])),
              'dbin_bitwise_equal_all': bool(np.array_equal(dbin_r, dbin_n)), 'hit_frac': float((hit_n >= 0).mean())}
        NK = self.N * K
        S, A = basis.S, basis.A
        hr = torch.empty(NK, S, dtype=torch.float32); hs = torch.zeros(NK, S, dtype=torch.float32); ga = torch.zeros(NK, A, dtype=torch.float32)
        leak_r = leak_s = 0.0; nfall = 0; nbin_eq = 0; nhit = 0; hr_max = 0.0
        cdev = DEV
        t0 = now()
        for a in range(0, NK, chunk):
            b = min(NK, a + chunk)
            pr = torch.arange(a, b, device=cdev) // K
            o = torch.as_tensor(ext['o'][a:b], device=cdev).double()
            h = self.raw_hats(chart, pr, o)
            w, lk, fb = self.deposit_weights(chart, pr, h)
            hr[a:b] = w.float().cpu(); leak_r += float(lk.sum()); nfall += int(fb.sum()); hr_max = max(hr_max, float(w.max()))
            hn = torch.as_tensor(hit_n[a:b], device=cdev); ok = hn >= 0
            if ok.any():
                j = hn[ok]
                ph = torch.as_tensor(ext['phit'][a:b], device=cdev)[ok].double()
                hh = self.raw_hats(chart, j, ph)
                m = torch.as_tensor(chart.mass, device=cdev)[j]
                leak_s += float(torch.where(m > 0, torch.zeros_like(hh), hh).sum())
                wl = torch.as_tensor(ext['wl'][a:b], device=cdev)[ok]
                dn = torch.as_tensor(dbin_n[a:b], device=cdev)[ok]
                bl, _, _ = C.bin_local(wl[:, 0], wl[:, 1], wl[:, 2])
                nbin_eq += int((bl == dn).sum()); nhit += int(ok.sum())
                tz, tp = within_bin(wl[:, 0], wl[:, 1], wl[:, 2], dn)
                idx = torch.arange(a, b)[ok.cpu()]
                hs[idx] = hh.float().cpu(); ga[idx] = basis.angular(tz, tp).float().cpu()
        st.update(hats_s=now() - t0, receiver_leak_mean=leak_r / NK, sender_leak_mean=leak_s / max(nhit, 1), deposit_fallback_rays=nfall,
                  hr_max=hr_max, ga_bin_equals_stored_dbin_frac=nbin_eq / max(nhit, 1), hit_rays=nhit)
        rw = torch.as_tensor(M86.ray_weights()).view(1, K).expand(self.N, K).reshape(-1).contiguous()
        rel = C.Relation(self.N, K, KAPPA, torch.as_tensor(hit_n).reshape(-1), torch.as_tensor(dbin_n).reshape(-1), rw,
                         domain=torch.zeros(NK, dtype=torch.bool), hr=hr, hs=hs, ga=ga)
        rel.prov = C.Prov(producer='lr3_132.LR3Backend.relation', representation='functional' if (S > 1 or A > 1) else 'scalar',
                          revisions={**self.revision(), 'chart': chart.digest()}, note=f'native K=512, basis {basis}')
        st['seconds'] = now() - t_all
        st['memory'] = {**gpu_mem(), 'rss_mib_before': rss0, 'rss_mib_after': rss_mib(),
                        'relation_tensor_mib': sum(x.numel() * x.element_size() for x in (hr, hs, ga, rel.hit, rel.dbin, rel.rw, rel.domain)) / 2 ** 20}
        if save:
            import train132 as TR
            t1 = now()
            g = self.G
            dig = TR.save_relation(save, scene='lr3', N=self.N, K=K, kappa=KAPPA, hit=rel.hit, dbin=rel.dbin, rw=rw,
                                   geo={'cen': g.PC, 'nrm': g.PN, 'tan': g.PT, 'area': g.PAREA, 'mat': g.PMAT}, mass=chart.mass,
                                   hr=hr, hs=hs, ga=ga, domain=rel.domain, mat_rows=self.npz['rows'], active=chart.active,
                                   basis=(basis.su, basis.sv, basis.az, basis.ap), revision={**self.revision(), 'chart': chart.digest()},
                                   prov=rel.prov, meta={'chart_stats': chart.stats, 'relation_stats': st, 'code_sha256': code_sha(),
                                                        'chart_box_lo': chart.lo.tolist(), 'chart_box_hi': chart.hi.tolist()})
            st['saved'] = {'path': str(save), 'digest': dig, 'bytes': Path(save).stat().st_size, 'save_s': now() - t1}
        self.ledger.consume('relation', [], rel.prov)
        if dev is not None:
            rel = rel.to(dev)
        rel.stats = st
        return rel

    # ============================================================================================================ source
    @staticmethod
    def _as_lights(lights):
        if isinstance(lights, (P.SceneLights, P.Lights)):
            return lights
        if lights is None:
            return P.SceneLights(64)
        return P.Lights(list(lights))

    def source(self, lights, basis=H2_BASIS, seed=7, return_stats=False):
        """(s [N, 64, 3], sigma [N, S, 64, 3]) float32. s: pt114a.Ctx.source / _source_points statements, same seeds and host
        reduction (bitwise to the native call on this stack). sigma from the same source points / lanes and values."""
        L = self._as_lights(lights)
        chart = self.chart(basis); S = basis.S
        c = self.ctx
        t0 = now()
        if isinstance(L, P.SceneLights):
            m = L.m
            Np = self.N * PSRC * m
            lane = dr.arange(U, Np)
            pt_ = lane // m; pid = pt_ // PSRC
            p, nn, (t, bv, n) = c.patch_point(pid, dr.gather(F, c.UP[0], pt_), dr.gather(F, c.UP[1], pt_))
            rng = mi.PCG32(size=Np, initstate=mi.UInt64(seed), initseq=mi.UInt64(0))
            it = dr.zeros(mi.Interaction3f, Np)
            it.p = p + nn * 1e-4; it.n = nn
            ds, ew = c.scene.sample_emitter_direction(it, mi.Point2f(rng.next_float32(), rng.next_float32()), True)
            cs = dr.dot(ds.d, nn)
            on = (ds.pdf > 0) & (cs > 1e-6)
            e = [dr.select(on, ch * cs, 0.0) for ch in (ew.x, ew.y, ew.z)]
            bn = c.bin_of(dr.dot(ds.d, t), dr.dot(ds.d, bv), dr.dot(ds.d, n))
            slot = pid * NB + bn
            dr.eval(e, slot); dr.sync_thread()
            sl = np.asarray(slot)
            s = np.stack([np.bincount(sl, weights=np.asarray(e[ch], np.float64), minlength=self.N * NB) for ch in range(3)], -1)
            s = (s / (PSRC * m)).reshape(self.N, NB, 3).astype(np.float32)
            # sigma: hats of the PSRC source points (identical for the m emitter samples of a point)
            dr.eval(p, pt_); dr.sync_thread()
            pts = np.asarray(pt_).astype(np.int64)[::m]
            pp = np.stack([np.asarray(p.x)[::m], np.asarray(p.y)[::m], np.asarray(p.z)[::m]], 1).astype(np.float64)
            pidp = pts // PSRC
            w, lk, fb = self.deposit_weights(chart, torch.as_tensor(pidp, device=DEV), self.raw_hats(chart, torch.as_tensor(pidp, device=DEV), torch.as_tensor(pp, device=DEV)))
            w = w.cpu().numpy()                                                     # [N * PSRC, S]
            ln = np.asarray(lane).astype(np.int64) // m                                              # point index per lane
            sig = np.zeros((self.N * S * NB, 3))
            pidl, bnl = sl // NB, sl % NB
            for s_ in range(S):
                idx = (pidl * S + s_) * NB + bnl
                ws = w[ln, s_]
                for ch in range(3):
                    sig[:, ch] += np.bincount(idx, weights=np.asarray(e[ch], np.float64) * ws, minlength=self.N * S * NB)
            sigma = (sig / (PSRC * m)).reshape(self.N, S, NB, 3).astype(np.float32)
            kind = f'SceneLights(m={m}, seed={seed})'
        else:
            Np = self.N * PSRC
            lane = dr.arange(U, Np)
            pid = lane // PSRC
            p, nn, (t, bv, n) = c.patch_point(pid, dr.gather(F, c.UP[0], lane), dr.gather(F, c.UP[1], lane))
            s = np.zeros((self.N * NB, 3)); sig = np.zeros((self.N * S * NB, 3))
            per_light = []
            for l in range(L.n):
                dl = L.pos[l] - p
                d2 = dr.squared_norm(dl); dist = dr.sqrt(d2)
                wl = dl * dr.rcp(dist)
                cs = dr.dot(wl, nn)
                on = (cs > 1e-6) & (dr.dot(-wl, L.axis[l]) > L.cc[l])
                r = mi.Ray3f(p + nn * 1e-4, wl)
                r.maxt = dist * (1.0 - 1e-4)
                occ = c.scene.ray_test(r, on)
                e = dr.select(on & ~occ, cs * dr.rcp(d2), 0.0)
                bn = c.bin_of(dr.dot(wl, t), dr.dot(wl, bv), dr.dot(wl, n))
                ch_ = [e * L.rgb[l].x, e * L.rgb[l].y, e * L.rgb[l].z]
                slot = pid * NB + bn
                dr.eval(ch_, slot); dr.sync_thread()
                sl = np.asarray(slot)
                for ch in range(3):
                    s[:, ch] += np.bincount(sl, weights=np.asarray(ch_[ch], np.float64), minlength=self.N * NB)
                per_light.append((sl, [np.asarray(ch_[ch], np.float64) for ch in range(3)]))
            dr.eval(p); dr.sync_thread()
            pp = np.stack([np.asarray(p.x), np.asarray(p.y), np.asarray(p.z)], 1).astype(np.float64)
            pid_t = torch.as_tensor(np.arange(Np) // PSRC, device=DEV)
            w, lk, fb = self.deposit_weights(chart, pid_t, self.raw_hats(chart, pid_t, torch.as_tensor(pp, device=DEV)))
            w = w.cpu().numpy()
            for sl, chv in per_light:
                pidl, bnl = sl // NB, sl % NB
                for s_ in range(S):
                    idx = (pidl * S + s_) * NB + bnl
                    for ch in range(3):
                        sig[:, ch] += np.bincount(idx, weights=chv[ch] * w[:, s_], minlength=self.N * S * NB)
            s = (s / PSRC).reshape(self.N, NB, 3).astype(np.float32)
            sigma = (sig / PSRC).reshape(self.N, S, NB, 3).astype(np.float32)
            kind = f'point lights ({L.n})'
        dr.flush_malloc_cache()
        h = hashlib.sha256(s.tobytes()); h.update(sigma.tobytes())
        self.last_source_rev = h.hexdigest()
        if not return_stats:
            return s, sigma
        rec = np.einsum('ns,nsmc->nmc', chart.mass, sigma.astype(np.float64))
        st = {'kind': kind, 'seconds': now() - t0, 'sigma_identity_rel_l1': float(np.abs(rec - s).sum() / max(np.abs(s).sum(), 1e-300)),
              'sigma_identity_max_abs_over_max_s': float(np.abs(rec - s).max() / max(np.abs(s).max(), 1e-300)),
              'source_point_leak_mean': float(lk.mean()), 'source_point_fallback': int(fb.sum()), 'sigma_max': float(sigma.max()),
              'sigma_min': float(sigma.min()), 'sigma_float16_finite': bool(np.isfinite(sigma.astype(np.float16)).all()), 's_sum': float(s.sum())}
        return s, sigma, st

    # ============================================================================================================ pointwise probes
    def _probe_chunk(self, L, sd, lane0, nl, ns, kmax):
        """pt114a.Ctx.field_components launch statements (pt114a.py:388-394) on lanes [lane0, lane0 + nl) of a launch with launch
        seed sd (PCG32 lane i: (sd + i, i), identical to the full-launch constructor). kmax = 2 keeps the f2 column unchanged."""
        c = self.ctx
        lane = dr.arange(U, nl) + lane0
        rng = mi.PCG32(size=nl, initstate=sd + mi.UInt64(lane0), initseq=mi.UInt64(lane0))
        slot = lane % ns; pid = slot // NB; bn = slot % NB
        a0 = rng.next_float32(); b0 = rng.next_float32()
        p, nn, (t, bv, n) = c.patch_point(pid, a0, b0)
        ta = rng.next_float32(); tb = rng.next_float32()
        local = c.dir_in_bin(bn, ta, tb)
        w = t * local.x + bv * local.y + n * local.z
        ok = dr.dot(w, nn) > 1e-3
        ray = mi.Ray3f(p + w * 2e-3, -w)
        a, okp = c.trace(ray, nl, rng, sd, 'MI', kmax, L, 'probe', probe_y=p, probe_ok=ok)
        f2 = [a.get(f'f2{ch}', F(0.0)) for ch in range(3)]
        out = [slot, p.x, p.y, p.z, ta, tb, f2[0], f2[1], f2[2], okp]
        dr.eval(out); dr.sync_thread()
        r = [np.asarray(x) for x in out]
        dr.flush_malloc_cache()
        return {'slot': r[0].astype(np.int64), 'p': np.stack(r[1:4], 1).astype(np.float64), 'tz': r[4], 'tp': r[5],
                'val': np.stack(r[6:9], 1).astype(np.float32), 'ok': r[9].astype(bool)}

    def probe_samples(self, lights, spp, seed, b=16, kmax=2, chunk=None, keep=True):
        """Pointwise version of pt114a.Ctx.field_components: launches of b samples per (patch, bin), launch seed seed * 1000003 +
        launch, lanes chunked exactly. Returns per-sample arrays (keep) and per-slot sum / sum of squares / count (float64)."""
        L = self._as_lights(lights)
        ns = self.N * NB
        chunk = chunk or self.cfg['lane_chunk']
        acc = np.zeros((ns, 3)); acc2 = np.zeros((ns, 3)); cnt = np.zeros(ns)
        parts = []
        launch = 0
        for done in range(0, spp, b):
            bb = min(b, spp - done)
            sd = dr.opaque(mi.UInt64, seed * 1000003 + launch); launch += 1
            for a in range(0, ns * bb, chunk):
                r = self._probe_chunk(L, sd, a, min(chunk, ns * bb - a), ns, kmax)
                v = r['val'].astype(np.float64) * r['ok'][:, None]
                for ch in range(3):
                    acc[:, ch] += np.bincount(r['slot'], weights=v[:, ch], minlength=ns)
                    acc2[:, ch] += np.bincount(r['slot'], weights=v[:, ch] ** 2, minlength=ns)
                cnt += np.bincount(r['slot'], weights=r['ok'].astype(np.float64), minlength=ns)
                if keep:
                    parts.append(r)
        out = {'sum': acc, 'sum2': acc2, 'cnt': cnt}
        if keep:
            out['samples'] = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
        return out

    def write_sidecar(self, item_path, out_path, m=2, basis=H2_BASIS, seed_offset=SC_SEED_OFFSET, compress=False):
        """IFACE132 pointwise single-flight sidecar for one item (same lights as the item; train114c Item format).
        Per light j: sigma (functional source), m probe samples per (patch, bin) at seed = item light seed + seed_offset (one launch,
        b = m), u / v = chart(p), tz / tp = the within-bin direction coordinates (dir_in_bin arguments = core132.bin_local
        convention), val = the probe's f2 contribution, ok = probe validity."""
        t_all = now()
        item_path = Path(item_path)
        split, i, seed_of = item_light_seeds(item_path)
        z = np.load(item_path)
        lights = json.loads(str(z['lights'])); s_item = z['s']
        chart = self.chart(basis)
        Lc = len(lights); ns = self.N * NB; M = ns * m
        sig = np.zeros((Lc, self.N, basis.S, NB, 3), np.float16)
        pid = np.zeros((Lc, M), np.int32); bn = np.zeros((Lc, M), np.uint8)
        u = np.zeros((Lc, M), np.float16); v = np.zeros_like(u); tz = np.zeros_like(u); tp = np.zeros_like(u)
        val = np.zeros((Lc, M, 3), np.float32); ok = np.zeros((Lc, M), bool)
        par = []; T = {'source_s': 0.0, 'probe_s': 0.0}
        for j, pos in enumerate(lights):
            L = P.Lights([{'pos': pos, 'rgb': [INTENSITY] * 3}])
            t0 = now()
            s, sg, sst = self.source(L, basis, return_stats=True)
            T['source_s'] += now() - t0
            par.append({'light': j, 's_bitwise_equal_item': bool(np.array_equal(s, s_item[j])), 's_rel_l1_vs_item': rel_l1(s, s_item[j]),
                        's_max_rel_vs_item': max_rel_floor(s, s_item[j]), 'sigma_identity_rel_l1': sst['sigma_identity_rel_l1'],
                        'sigma_max': sst['sigma_max'], 'source_point_leak_mean': sst['source_point_leak_mean']})
            sig[j] = sg.astype(np.float16)
            t0 = now()
            r = self.probe_samples(L, m, seed_of(j) + seed_offset, b=m, kmax=2)['samples']
            T['probe_s'] += now() - t0
            sl = r['slot']
            pid[j] = sl // NB; bn[j] = sl % NB
            pt = torch.as_tensor(pid[j].astype(np.int64), device=DEV)
            uu, vv = chart.uv(pt, torch.as_tensor(r['p'], device=DEV))
            u[j] = uu.clamp(0, 1).cpu().numpy().astype(np.float16); v[j] = vv.clamp(0, 1).cpu().numpy().astype(np.float16)
            tz[j] = r['tz'].astype(np.float16); tp[j] = r['tp'].astype(np.float16)
            val[j] = r['val']; ok[j] = r['ok']
        meta = {'format': 'pt132/v1', 'scene': 'lr3', 'item': str(item_path), 'split': split, 'item_index': i,
                'estimator': 'pt114a.Ctx.trace probe mode, kmax 2 (f2 column only; per-lane PCG32 streams, truncation leaves f2 unchanged), '
                             'field_components sampling (patch_point area-uniform point, dir_in_bin uniform direction, probe validity 1 mm)',
                'samples_per_patch_bin': m, 'seeds': [seed_of(j) + seed_offset for j in range(Lc)], 'seed_rule': f'item light seed + {seed_offset}',
                'launch_seed_rule': 'seed * 1000003 + launch (one launch of b = m)', 'basis': [basis.su, basis.sv, basis.az, basis.ap],
                'chart_digest': chart.digest(), 'stack': {'mitsuba': mi.__version__, 'drjit': dr.__version__, 'torch': torch.__version__},
                'code_sha256': code_sha(), 'source_parity': par, 'light_intensity': INTENSITY}
        t0 = now()
        out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_name(out_path.name + '.tmp.npz')
        (np.savez_compressed if compress else np.savez)(tmp, sigma=sig, pid=pid, bn=bn, u=u, v=v, tz=tz, tp=tp, val=val, ok=ok, meta=json.dumps(meta))
        os.replace(tmp, out_path)
        T['write_s'] = now() - t0; T['total_s'] = now() - t_all
        return {'path': str(out_path), 'bytes': out_path.stat().st_size, 'M_per_light': M, 'lights': Lc, 'timing': T, 'source_parity': par,
                'ok_frac': float(ok.mean())}

    # ============================================================================================================ camera frame
    def _ctx_for(self, res):
        res = tuple(res)
        if res not in self._ctx_res:
            self._ctx_res[res] = P.Ctx(P.load_scene(self.xml, res, **self.kw), geom=self.G)
        return self._ctx_res[res]

    def _cam_launch(self, c, sensor, L, sd, bb, Bd=None):
        """One camera launch: pt114a.Ctx.gen_rays (explicit sensor) + pt114a.Ctx.trace mode 'ecro', kmax 2 statements
        (pt114a.py:219-255, 318-327), recording the vertex-2 readout inputs, + EMIT at the first camera hit (new)."""
        W, H = sensor.film().crop_size()
        n = W * H; Nl = n * bb
        rng = mi.PCG32(size=Nl, initstate=sd, initseq=mi.UInt64(0))
        lane = dr.arange(U, Nl)
        pix = lane % n
        jx, jy = rng.next_float32(), rng.next_float32()
        pos = mi.Point2f((F(pix % W) + jx) / W, (F(pix // W) + jy) / H)
        ray, _ = sensor.sample_ray(0.0, 0.5, pos, mi.Point2f(0.5, 0.5))
        ray = mi.Ray3f(ray)
        si0 = c.scene.ray_intersect(ray)                          # EMIT (new component): emitter radiance at the first camera hit
        emit = si0.emitter(c.scene).eval(si0, si0.is_valid())
        thr = mi.Color3f(1.0)
        active = mi.Bool(True)
        out = {}

        def add(name, col):
            for i, ch in enumerate((col.x, col.y, col.z)):
                key = f'{name}{i}'
                out[key] = out[key] + ch if key in out else ch
        rec = None
        for k in range(1, 3):
            si, sid, pid, ok = c.surface(ray, active)
            active &= ok
            active &= si.wi.z > 1e-6
            if k == 2:
                q = U(dr.maximum(pid, 0))
                fr = c.patch_frame(q)
                lxyz = [dr.dot(-ray.d, v_) for v_ in fr]
                bn = c.bin_of(*lxyz)
                if Bd is not None:
                    i3 = (q * NB + bn) * 3
                    hl = thr * mi.Color3f(dr.gather(F, Bd, i3, active), dr.gather(F, Bd, i3 + 1, active), dr.gather(F, Bd, i3 + 2, active))
                    add('hl', dr.select(active, hl, 0.0))
                rec = [thr.x, thr.y, thr.z, I32(q), I32(bn), lxyz[0], lxyz[1], lxyz[2], si.p.x, si.p.y, si.p.z, active]
            cc = thr * c.nee(si, None, L, rng, active)
            add('e1' if k == 1 else 'e2', cc)
            if k == 2:
                break
            bs, w = si.bsdf().sample(c.bctx, si, rng.next_float32(), mi.Point2f(rng.next_float32(), rng.next_float32()), active)
            valid = active & (bs.pdf > 0) & (dr.max(w) > 0)
            thr = thr * dr.select(valid, w, 0.0)
            active &= valid
            ray = si.spawn_ray(si.to_world(bs.wo))
        add('emit', emit)
        keys = sorted(out)
        bufs = []
        vals = [out[k_] for k_ in keys]
        dr.eval(vals, pix, rec); dr.sync_thread()
        for v_ in vals:                                           # pt114a.accum: float32 scatter per launch
            buf = dr.zeros(F, n)
            dr.scatter_reduce(dr.ReduceOp.Add, buf, v_, pix)
            bufs.append(buf)
        dr.eval(bufs); dr.sync_thread()
        sums = {k_: np.asarray(b_, np.float64) for k_, b_ in zip(keys, bufs)}
        rt = [x.torch() for x in rec]
        lanes = {'thr': torch.stack(rt[0:3], 1).float(), 'pid': rt[3].long(), 'bn': rt[4].long(), 'wl': torch.stack(rt[5:8], 1).float(),
                 'p2': torch.stack(rt[8:11], 1).double(), 'act': rt[11].bool(), 'pix': torch.arange(Nl, device=DEV) % n}
        return sums, lanes, (W, H)

    @staticmethod
    def _readout(tabs, lanes, n, chunk=1 << 18):
        """HIGH at x2 from per-lane readout inputs: returns per-pixel float32 sums {HIGH_single, HIGH_tail} [n, 3] (torch)."""
        out = {}
        Nl = lanes['pid'].numel()
        if 'b_single' in tabs:
            chart = tabs['chart']; basis = chart.basis
            bt = tabs['b_single']; tl = tabs.get('tail')
            hs = torch.zeros(n, 3, device=DEV); ht = torch.zeros(n, 3, device=DEV)
            for a in range(0, Nl, chunk):
                sl = slice(a, min(Nl, a + chunk))
                pid, bnl, act, thr, pix = lanes['pid'][sl], lanes['bn'][sl], lanes['act'][sl], lanes['thr'][sl], lanes['pix'][sl]
                hsp = LR3Backend.raw_hats(chart, pid, lanes['p2'][sl]).float()
                wl = lanes['wl'][sl]
                tz, tp = within_bin(wl[:, 0], wl[:, 1], wl[:, 2], bnl)
                gang = basis.angular(tz, tp).float()
                Lsing = torch.einsum('ms,ma,msac->mc', hsp, gang, bt[pid, :, bnl])
                hs.index_add_(0, pix, torch.where(act[:, None], thr * Lsing, torch.zeros_like(Lsing)))
                if tl is not None:
                    Lt = tl[pid, bnl]
                    ht.index_add_(0, pix, torch.where(act[:, None], thr * Lt, torch.zeros_like(Lt)))
            out['HIGH_single'] = hs
            if tl is not None:
                out['HIGH_tail'] = ht
        elif 'Bs' in tabs:
            for nm, key in (('HIGH_single', 'Bs'), ('HIGH_tail', 'Bt')):
                tb = tabs[key]; acc = torch.zeros(n, 3, device=DEV)
                pid, bnl, act, thr, pix = lanes['pid'], lanes['bn'], lanes['act'], lanes['thr'], lanes['pix']
                Lt = tb[pid, bnl]
                acc.index_add_(0, pix, torch.where(act[:, None], thr * Lt, torch.zeros_like(Lt)))
                out[nm] = acc
        return out

    def frame(self, lights=None, h2_tables=None, cam=None, spp=1, seed=4000, res=None, b=None):
        """Integrated camera frame (IFACE132 record). lights: SceneLights (default SceneLights(64)) / Lights / list of dicts.
        h2_tables (torch on cuda):
          {'B': [N, 64, 3]}                       native scalar table (HIGH_native = thr * B[x2], pt114a statements, exact),
          {'Bs', 'Bt': [N, 64, 3]}                scalar split (HIGH_single / HIGH_tail),
          {'b_single': [N, S, 64, A, 3], 'tail': [N, 64, 3], 'chart': core132.Chart}   functional single flight + broadcast tail.
          Optional 'prov': list of core132.Prov of the tables. Several kinds may be given together (parity).
        cam: None (scene sensor at res) or a Mitsuba sensor dict. Launch seeds seed * 1000003 + launch, b spp per launch (default spp:
        one launch, as rt117 / eval frames)."""
        L = self._as_lights(lights)
        res = tuple(res or self.res)
        c = self._ctx_for(res) if cam is None else self.ctx
        sensor = c.scene.sensors()[0] if cam is None else mi.load_dict(cam)
        tabs = h2_tables or {}
        Bkeep = tabs['B'].float().contiguous().reshape(-1) if 'B' in tabs else None
        Bd = E.t2d(Bkeep) if Bkeep is not None else None
        b = b or spp
        acc = {}; tor = {}
        t0 = now(); launch = 0; t_dr = t_rd = 0.0
        for done in range(0, spp, b):
            bb = min(b, spp - done)
            sd = dr.opaque(mi.UInt64, seed * 1000003 + launch); launch += 1
            torch.cuda.synchronize()
            ta = now()
            sums, lanes, (W, H) = self._cam_launch(c, sensor, L, sd, bb, Bd)
            tb_ = now(); t_dr += tb_ - ta
            for k_, v_ in sums.items():
                acc[k_] = acc.get(k_, 0.0) + v_
            for k_, v_ in self._readout(tabs, lanes, W * H).items():
                tor[k_] = tor.get(k_, 0.0) + v_.double().cpu().numpy()
            torch.cuda.synchronize(); t_rd += now() - tb_
            del lanes
        sync()
        wall = now() - t0
        comp = {}
        for nm, key in (('EMIT', 'emit'), ('E1', 'e1'), ('E2', 'e2'), ('HIGH_native', 'hl')):
            if f'{key}0' in acc:
                comp[nm] = (np.stack([acc[f'{key}{ch}'] for ch in range(3)], -1) / spp).reshape(H, W, 3).astype(np.float32)
        for nm, v_ in tor.items():
            comp[nm] = (v_ / spp).reshape(H, W, 3).astype(np.float32)
        if 'HIGH_single' in comp:
            high = comp['HIGH_single'] + comp.get('HIGH_tail', 0.0)
        else:
            high = comp.get('HIGH_native', np.zeros((H, W, 3), np.float32))
        fx = np.concatenate([comp['E1'].transpose(2, 0, 1), comp['E2'].transpose(2, 0, 1), np.asarray(high, np.float32).transpose(2, 0, 1)])
        events = {'EMIT': 0, 'E1': 1, 'E2': 2, 'HIGH_native': '>=3', 'HIGH_single': 3, 'HIGH_tail': '>=4'}
        prov = [C.Prov(producer='lr3_132.LR3Backend.frame', representation='physical',
                       revisions={**self.revision(), 'resolution': list(res), 'spp': spp, 'seed': seed},
                       note='EMIT / E1 / E2 explicit physical (pt114a statements); EMIT is a documented LR3 addition').to_json()]
        for p_ in tabs.get('prov', []):
            prov.append(p_.to_json() if isinstance(p_, C.Prov) else p_)
        return {'components': comp, 'events': {k_: v_ for k_, v_ in events.items() if k_ in comp}, 'frame_xri': fx.astype(np.float32),
                'provenance': prov, 'timing': {'wall_s': wall, 'drjit_launch_and_host_sums_s': t_dr, 'torch_readout_s': t_rd, 'launches': launch, 'res': [W, H], 'spp': spp},
                'note': 'frame_xri = [E1, E2, HIGH] (9, H, W); EMIT excluded (added after reconstruction)'}

    # ============================================================================================================ native mode
    def load_native_model(self, ckpt=CKPT):
        model = M86.ECRO().to(DEV)
        model.mat_states = torch.as_tensor(self.npz['rows'], device=DEV)
        model.load_state_dict(torch.load(ckpt, map_location=DEV)); model.eval()
        return model

    def integrated_scalar_tables(self, model, gs, rel_scalar, s):
        """Integrated scalar path: core132.ECROH2(SCALAR) (native trunk) + apply_h2 + bin_mean_tables. s [N, 64, 3] numpy / torch."""
        h2 = C.ECROH2(C.SCALAR, native=model).to(DEV)
        st = torch.as_tensor(s, device=DEV).float()
        with torch.no_grad():
            f = h2.factors(gs)
            out = C.apply_h2(f, gs, rel_scalar, st[None, :, None], torch.ones(self.N, 1, device=DEV), C.SCALAR)
            Bs, Bt = C.bin_mean_tables(f, out['y_single'], out['y_tail'], torch.ones(self.N, 1, device=DEV))
        return Bs[0], Bt[0], f


def outgoing_coeffs_blocked(f, y, block=1024):
    """core132.outgoing_coeffs evaluated per patch block (same einsum per block; bounds the intermediate memory)."""
    N = y.shape[1]
    outs = []
    for a in range(0, N, block):
        sl = slice(a, min(N, a + block))
        fb = {'a': f['a'][sl]}
        if 'phi' in f:
            fb['phi'] = f['phi'][sl]
        outs.append(C.outgoing_coeffs(fb, y[:, sl]))
    return torch.cat(outs, 1)


# ================================================================================================================ selftest
def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def selftest(stages, out_json):
    res = json.loads(out_json.read_text()) if out_json.exists() else {}
    res['versions'] = E.versions(); res['code_sha256'] = code_sha(); res['date'] = time.strftime('%Y-%m-%d %H:%M:%S')
    torch.cuda.set_per_process_memory_fraction(min(1.0, 4.0 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))

    def stage_reset():
        # release cached device memory between stages: the torch allocator state (memory fraction cap 4 GB) was observed to change
        # the generator's float32 results by ~3e-7 rel L1 (cuBLAS workspace / algorithm selection under memory pressure)
        import gc
        gc.collect(); torch.cuda.empty_cache(); dr.flush_malloc_cache(); torch.cuda.reset_peak_memory_stats()

    def save():
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=1, default=_json_default))

    be = LR3Backend()
    res['A_load'] = {'geo_identity': be.geo_identity, 'init_s': be.T['init_s'], 'N': be.N,
                     'geometry_npz_sha256_ok': hashlib.sha256((be.data / 'geometry.npz').read_bytes()).hexdigest() == GEOM_NPZ_SHA}
    item0 = be.data / 'train' / 'g000.npz'

    if 'A' in stages:
        stage_reset()
        ch = be.chart(H2_BASIS)
        chs = be.chart(C.SCALAR)
        res['A_chart'] = {'h2': ch.stats, 'scalar_mass_all_one': bool(np.all(chs.mass == 1.0)), 'digest_h2': ch.digest()}
        save(); print('A done', flush=True)

    if 'B' in stages:
        stage_reset()
        relp = OUT / 'relation132_lr3.pt'
        rel = be.relation(H2_BASIS, dev=None, save=relp)
        rs = be.relation(C.SCALAR, dev=None)
        res['B_relation'] = {'h2': rel.stats, 'scalar': {k: v for k, v in rs.stats.items() if k != 'memory'},
                             'scalar_hr_hs_ga_all_one': bool((rs.hr == 1).all() and (rs.ga[rs.hit >= 0] == 1).all() and (rs.hs[rs.hit >= 0] == 1).all())}
        try:
            import train132 as TR
            bd = TR.load_relation(relp, 'cpu')
            res['B_relation']['reload'] = {'digest_ok': True, 'basis': list(bd.basis), 'hr_equal': bool(torch.equal(bd.rel.hr, rel.hr)),
                                           'mass_shape': list(bd.mass.shape)}
        except Exception as e:                               # noqa: BLE001
            res['B_relation']['reload'] = {'error': repr(e)}
        save(); print('B done', flush=True)

    if 'C' in stages:
        stage_reset()
        r = {}
        L = P.SceneLights(64)
        s_n = be.ctx.source(L)
        s, sg, st = be.source(L, H2_BASIS, return_stats=True)
        r['scene_light'] = {**st, 's_bitwise_equal_pt114a': bool(np.array_equal(s, s_n)), 's_max_rel_vs_pt114a': max_rel_floor(s, s_n)}
        zt = np.load(REPO / 'results' / 'ecro_lr3_114c' / 'eval' / 'table_VDEN_F_10202.npz')
        r['scene_light']['s_rel_l1_vs_stored_3090'] = rel_l1(s, zt['s'])
        s1, sg1, st1 = be.source(L, C.SCALAR, return_stats=True)
        r['scene_light_scalar'] = {'sigma_equals_s_bitwise': bool(np.array_equal(sg1[:, 0], s)), **st1}
        z = np.load(item0)
        pos = json.loads(str(z['lights']))[0]
        Lp = P.Lights([{'pos': pos, 'rgb': [INTENSITY] * 3}])
        sp_n = be.ctx.source(Lp)
        sp, sgp, stp = be.source(Lp, H2_BASIS, return_stats=True)
        r['point_light_item0_l0'] = {**stp, 's_bitwise_equal_pt114a': bool(np.array_equal(sp, sp_n)), 's_bitwise_equal_item': bool(np.array_equal(sp, z['s'][0])),
                                     's_rel_l1_vs_item': rel_l1(sp, z['s'][0]), 's_max_rel_vs_item': max_rel_floor(sp, z['s'][0])}
        res['C_source'] = r
        save(); print('C done', flush=True)

    if 'D' in stages:
        stage_reset()
        r = {}
        z = np.load(item0)
        pos = json.loads(str(z['lights']))[0]
        L = P.Lights([{'pos': pos, 'rgb': [INTENSITY] * 3}])
        ns = be.N * NB
        _, _, seed_of = item_light_seeds(item0)
        sd = dr.opaque(mi.UInt64, (seed_of(0) + SC_SEED_OFFSET) * 1000003)
        a2 = be._probe_chunk(L, sd, 0, ns, ns, 2); a5 = be._probe_chunk(L, sd, 0, ns, ns, 5)
        r['truncation_kmax2_vs_kmax5'] = {'f2_bitwise_equal': bool(np.array_equal(a2['val'], a5['val'])), 'ok_equal': bool(np.array_equal(a2['ok'], a5['ok'])),
                                          'p_equal': bool(np.array_equal(a2['p'], a5['p'])), 'lanes': ns}
        full = be._probe_chunk(L, sd, 0, ns * 2, ns, 2)
        part = be._probe_chunk(L, sd, ns, ns, ns, 2)
        r['lane_chunking_exact'] = bool(np.array_equal(full['val'][ns:], part['val']) and np.array_equal(full['p'][ns:], part['p']))
        # item-seed reproduction of the stored f2 (gen114a: field_deep, 64 spp, b = 16, seed = item light seed)
        t0 = now()
        rp = be.probe_samples(L, SPLIT_SPP['train'], seed_of(0), b=16, kmax=2, keep=False)
        f2r = (rp['sum'] / np.maximum(rp['cnt'], 1)[:, None]).reshape(be.N, NB, 3).astype(np.float32)
        r['item_reproduction'] = {'spp': 64, 'seconds': now() - t0, 'rel_l1_vs_item_f2': rel_l1(f2r, z['f2'][0]),
                                  'max_abs': float(np.abs(f2r - z['f2'][0]).max()), 'exact_equal_frac': float((f2r == z['f2'][0]).mean()),
                                  'max_rel_floor': max_rel_floor(f2r, z['f2'][0]), 'sum_ratio': float(f2r.sum() / z['f2'][0].sum())}
        # independent native field_components (seed = item light seed + CHECK offset, 16 spp, b = 2) and its pointwise twin
        sc2 = seed_of(0) + CHECK_SEED_OFFSET
        t0 = now(); f2_fc, fh_fc, cnt_fc = be.ctx.field_components(L, 16, sc2, b=2); t_fc = now() - t0
        dr.flush_malloc_cache()
        rr = be.probe_samples(L, 16, sc2, b=2, kmax=2, keep=False)
        mref = rr['sum'] / np.maximum(rr['cnt'], 1)[:, None]
        var = np.maximum(rr['sum2'] / np.maximum(rr['cnt'], 1)[:, None] - mref ** 2, 0) * (rr['cnt'] / np.maximum(rr['cnt'] - 1, 1))[:, None]
        r['pointwise_twin_vs_field_components'] = {'rel_l1': rel_l1(mref.reshape(be.N, NB, 3).astype(np.float32), f2_fc),
                                                   'count_equal': bool(np.array_equal(rr['cnt'].reshape(be.N, NB).astype(np.float32), cnt_fc)),
                                                   'field_components_s': t_fc}
        # sidecar-style samples: m = 2 per slot at the sidecar seed
        t0 = now()
        sc = be.probe_samples(L, 2, seed_of(0) + SC_SEED_OFFSET, b=2, kmax=2)
        t_sc = now() - t0
        msc = sc['sum'] / np.maximum(sc['cnt'], 1)[:, None]

        def zstats(mean_a, n_a, mean_b, n_b, varr):
            ok = (n_a > 0) & (n_b > 0) & (varr.sum(1) > 0)
            d = (mean_a - mean_b).sum(1)[ok]
            se = np.sqrt(varr.sum(1)[ok] * (1 / n_a[ok] + 1 / n_b[ok]))
            zz = d / se
            # totals (light-level) and per-patch aggregates
            tot_d = float(((mean_a - mean_b).sum(1) * ok).sum()); tot_se = float(np.sqrt((varr.sum(1) * (1 / np.maximum(n_a, 1) + 1 / np.maximum(n_b, 1)) * ok).sum()))
            pa = np.bincount(np.nonzero(ok)[0] // NB, weights=d, minlength=be.N); pv = np.bincount(np.nonzero(ok)[0] // NB, weights=se ** 2, minlength=be.N)
            zp = pa[pv > 0] / np.sqrt(pv[pv > 0])
            return {'slots': int(ok.sum()), 'z_mean': float(zz.mean()), 'z_sd': float(zz.std()), 'frac_abs_gt_1.96': float((np.abs(zz) > 1.96).mean()),
                    'frac_abs_gt_3': float((np.abs(zz) > 3).mean()), 'z_quantiles': qd(zz, (.001, .01, .5, .99, .999)),
                    'total_rel_diff': tot_d / max(float((mean_b.sum(1) * ok).sum()), 1e-300), 'total_z': tot_d / max(tot_se, 1e-300),
                    'patch_z_mean': float(zp.mean()), 'patch_z_sd': float(zp.std()), 'patch_frac_abs_gt_3': float((np.abs(zp) > 3).mean()),
                    'note': 'RGB-sum per slot; se from the 16-sample reference variance (heavy-tailed estimand: z_sd > 1 expected from variance noise)'}
        fref = f2_fc.reshape(ns, 3).astype(np.float64); nref = cnt_fc.reshape(-1).astype(np.float64)
        r['sidecar_vs_independent_field_components'] = {**zstats(msc, sc['cnt'], fref, nref, var), 'm': 2, 'seconds_one_light': t_sc}
        # null control: an independent NATIVE field_components run with the same sample count (2 spp, third seed) vs the same
        # reference. Identical estimators -> the sidecar z distribution must match this one (the per-slot z is not N(0, 1) because
        # the 16-sample variance of the heavy-tailed f2 estimand is noisy).
        f2_n2, _, cnt_n2 = be.ctx.field_components(L, 2, seed_of(0) + CHECK_SEED_OFFSET + 1, b=2)
        dr.flush_malloc_cache()
        null = zstats(f2_n2.reshape(ns, 3).astype(np.float64), cnt_n2.reshape(-1).astype(np.float64), fref, nref, var)
        r['null_native2spp_vs_independent_field_components'] = null
        nit = 64 * cnt_fc.reshape(-1) / 16.0
        r['sidecar_vs_item_f2'] = {**zstats(msc, sc['cnt'], z['f2'][0].reshape(ns, 3).astype(np.float64), nit, var),
                                   'note2': 'item counts approximated as 64 x the reference valid fraction'}
        r['null_native2spp_vs_item_f2'] = zstats(f2_n2.reshape(ns, 3).astype(np.float64), cnt_n2.reshape(-1).astype(np.float64),
                                                 z['f2'][0].reshape(ns, 3).astype(np.float64), nit, var)
        # two-sample KS distance between the sidecar and null per-slot z distributions (same slots / reference / variance)
        def zvec(ma, na):
            ok = (na > 0) & (nref > 0) & (var.sum(1) > 0)
            return ((ma - fref).sum(1)[ok] / np.sqrt(var.sum(1)[ok] * (1 / na[ok] + 1 / nref[ok])))
        za, zb = np.sort(zvec(msc, sc['cnt'])), np.sort(zvec(f2_n2.reshape(ns, 3).astype(np.float64), cnt_n2.reshape(-1).astype(np.float64)))
        grid = np.concatenate([za, zb])
        ks = float(np.abs(np.searchsorted(za, grid, 'right') / za.size - np.searchsorted(zb, grid, 'right') / zb.size).max())
        r['sidecar_vs_null_z_ks'] = {'ks': ks, 'ks_crit_0.001': float(1.95 * np.sqrt((za.size + zb.size) / (za.size * zb.size))),
                                     'n_sidecar': int(za.size), 'n_null': int(zb.size)}
        res['D_pointwise'] = r
        save(); print('D checks done', flush=True)
        side = OUT / 'dev' / 'sidecar_lr3' / 'train' / 'g000_pt132.npz'
        w = be.write_sidecar(item0, side, m=2)
        try:
            import train132 as TR
            ch = be.chart(H2_BASIS)
            it = TR.Item(item0, 'F', sidecar_root=OUT / 'dev' / 'sidecar_lr3')
            bt = TR.to_device(it.load(), DEV)
            w['train132_check_sidecar'] = TR.check_sidecar(bt, torch.as_tensor(ch.mass, device=DEV, dtype=torch.float32), be.N, H2_BASIS.S)
            del bt
        except Exception as e:                               # noqa: BLE001
            w['train132_check_sidecar'] = {'error': repr(e)}
        res['D_pointwise']['write_sidecar'] = w
        save(); print('D sidecar done', flush=True)

    if 'E' in stages:
        stage_reset()
        r = {}
        res_s, spp, seed = (160, 90), 2, 4000
        model = be.load_native_model()
        gs = be.geostate(DEV)
        s = be.ctx.source(P.SceneLights(64))
        with torch.no_grad():
            B = model.apply(model.factors(gs), gs, torch.as_tensor(s, device=DEV)[None])[0]
        cs = be._ctx_for(res_s)
        for sp in (1, spp):
            acc, _ = cs.render(P.SceneLights(64), sp, seed, 'ecro', B=P.fl(B.detach().cpu().numpy()), b=sp)
            W, H = res_s
            nat = P.pack(acc, W, H, sp)
            fr = be.frame(None, {'B': B, 'b_single': B[:, None, :, None, :].contiguous(), 'tail': torch.zeros_like(B),
                                 'chart': be.chart(C.SCALAR)}, spp=sp, seed=seed, res=res_s)
            cm = fr['components']
            r[f'spp{sp}'] = {'E1_bitwise': bool(np.array_equal(cm['E1'], nat['e1'])), 'E2_bitwise': bool(np.array_equal(cm['E2'], nat['e2'])),
                             'HIGH_native_bitwise': bool(np.array_equal(cm['HIGH_native'], nat['hl'])),
                             'E1_max_rel': max_rel_floor(cm['E1'], nat['e1']), 'E2_max_rel': max_rel_floor(cm['E2'], nat['e2']),
                             'HIGH_native_max_rel': max_rel_floor(cm['HIGH_native'], nat['hl']),
                             'HIGH_functional_S1A1_bitwise_vs_native': bool(np.array_equal(cm['HIGH_single'], nat['hl'])),
                             'HIGH_functional_S1A1_max_rel_vs_native': max_rel_floor(cm['HIGH_single'], nat['hl']),
                             'EMIT_sum': float(cm['EMIT'].sum()), 'EMIT_pixels_nonzero': int((cm['EMIT'].sum(-1) > 0).sum()),
                             'events': fr['events'], 'frame_xri_shape': list(fr['frame_xri'].shape)}
        # functional basis 3x3x3x3 with a spatially / angularly uniform b (= B broadcast): partition of unity -> HIGH == native
        ch = be.chart(H2_BASIS)
        bu = B[:, None, :, None, :].expand(be.N, H2_BASIS.S, NB, H2_BASIS.A, 3).contiguous()
        fr = be.frame(None, {'B': B, 'b_single': bu, 'chart': ch}, spp=1, seed=seed, res=res_s)
        r['functional_3333_uniform_b'] = {'max_rel_vs_HIGH_native': max_rel_floor(fr['components']['HIGH_single'], fr['components']['HIGH_native']),
                                          'rel_l1': rel_l1(fr['components']['HIGH_single'], fr['components']['HIGH_native'])}
        del bu
        # EMIT: the area light is outside the V0 camera frustum (EMIT == 0 there); check the component with a camera looking at it
        cen = next(V.mean(0) for (_, _, V, _, _, em) in be.ctx.meshes if em)
        o = [0.276962, 1.01795, -5.19292]
        cam = {'type': 'perspective', 'fov': 20.0, 'to_world': mi.ScalarTransform4f().look_at(origin=o, target=[float(x) for x in cen], up=[0, 1, 0]),
               'film': {'type': 'hdrfilm', 'width': 64, 'height': 48, 'rfilter': {'type': 'box'}}}
        fe = be.frame(None, {'B': B}, cam=cam, spp=1, seed=seed)['components']
        r['emit_camera_on_light'] = {'EMIT_center_pixel': fe['EMIT'][24, 32].tolist(), 'EMIT_pixels_nonzero': int((fe['EMIT'].sum(-1) > 0).sum()),
                                     'EMIT_max': float(fe['EMIT'].max()), 'xml_radiance': 112.799,
                                     'note': 'V0 camera: emitter outside the frustum (camera-local x/z = -1.10), so EMIT is identically 0 in LR3 V0 frames'}
        res['E_frame_scalar_exactness'] = r
        save(); print('E done', flush=True)

    if 'F' in stages:
        stage_reset()
        import rt117_lr3 as R
        r = {}
        assert C.sha256_file(CKPT, normalise_eol=False) == CKPT_SHA, 'checkpoint sha'
        t0 = now()
        rt = R.LR3(str(CKPT), 'B1', res=(640, 360), xml=be.xml, data=be.data)
        B_nat = rt.init_state(use_npz_relation=True).detach().clone()
        r['native_B1_init_s'] = now() - t0
        s_int = be.source(P.SceneLights(64), C.SCALAR)[0]
        r['source_int_vs_native_bitwise'] = bool(np.array_equal(s_int, rt.s[0].cpu().numpy()))
        gs = be.geostate(DEV)
        relS = be.relation(C.SCALAR, dev=DEV)
        Bs, Bt, _ = be.integrated_scalar_tables(rt.model, gs, relS, s_int)
        B_int = Bs + Bt
        zt = np.load(REPO / 'results' / 'ecro_lr3_114c' / 'eval' / 'table_VDEN_F_10202.npz')
        r['table'] = {'int_vs_native_rel_l1': rel_l1(B_int, B_nat), 'int_vs_native_max_rel': max_rel_floor(B_int, B_nat),
                      'native_vs_stored_3090_rel_l1': rel_l1(B_nat.cpu(), torch.as_tensor(zt['B'])), 'native_sum': float(B_nat.sum()),
                      'tolerance_wl117_table_rel_l1': 1e-4, 'brief_tolerance_rel_l1': 1.3e-7}
        r['table']['pass_brief'] = r['table']['int_vs_native_rel_l1'] <= 1.3e-7
        for sp in (1, 4):
            acc = rt.frame(rt.Bd, sp, 4000)
            nat = P.pack(acc, rt.W, rt.H, sp)
            fi = be.frame(None, {'B': B_int, 'Bs': Bs, 'Bt': Bt}, spp=sp, seed=4000)['components']
            fn = be.frame(None, {'B': B_nat}, spp=sp, seed=4000)['components']
            d = {'E1_bitwise': bool(np.array_equal(fi['E1'], nat['e1'])), 'E2_bitwise': bool(np.array_equal(fi['E2'], nat['e2'])),
                 'HIGH_nat_table_bitwise': bool(np.array_equal(fn['HIGH_native'], nat['hl'])),
                 'HIGH_int_table_max_rel': max_rel_floor(fi['HIGH_native'], nat['hl']), 'HIGH_int_table_rel_l1': rel_l1(fi['HIGH_native'], nat['hl']),
                 'HIGH_split_sum_rel_l1': rel_l1(fi['HIGH_single'] + fi['HIGH_tail'], nat['hl']),
                 'frame_total_int_max_rel': max_rel_floor(fi['E1'] + fi['E2'] + fi['HIGH_native'], nat['e1'] + nat['e2'] + nat['hl']),
                 'frame_total_int_rel_l1': rel_l1(fi['E1'] + fi['E2'] + fi['HIGH_native'], nat['e1'] + nat['e2'] + nat['hl']),
                 'EMIT_mean': float(fi['EMIT'].mean()), 'native_means': {k: float(v.mean()) for k, v in nat.items()}}
            d['pass_frames_1e-7'] = d['E1_bitwise'] and d['E2_bitwise'] and d['frame_total_int_rel_l1'] <= 1e-7
            r[f'frame_640x360_spp{sp}'] = d
        res['F_native_parity'] = r
        del rt
        torch.cuda.empty_cache()
        save(); print('F done', flush=True)

    if 'G' in stages:
        stage_reset()
        r = {}
        model = be.load_native_model()
        gs = be.geostate(DEV)
        torch.cuda.reset_peak_memory_stats()
        t0 = now()
        rel = be.relation(H2_BASIS, dev=DEV)
        r['relation_build'] = {'seconds': now() - t0, **rel.stats['memory'], 'state_rays_s': rel.stats['state_rays_s'], 'hats_s': rel.stats['hats_s']}
        s, sg = be.source(P.SceneLights(64), H2_BASIS)
        ch = be.chart(H2_BASIS)
        torch.manual_seed(13201)
        h2 = C.ECROH2(H2_BASIS, native=model).to(DEV)
        torch.cuda.reset_peak_memory_stats(); sync(); t0 = now()
        with torch.no_grad():
            f = h2.factors(gs)
            mass = torch.as_tensor(ch.mass, device=DEV, dtype=torch.float32)
            out = C.apply_h2(f, gs, rel, torch.as_tensor(sg, device=DEV)[None], mass, H2_BASIS)
            bf = outgoing_coeffs_blocked(f, out['y_single'])[0]
            Bs_f, Bt_f = C.bin_mean_tables(f, out['y_single'], out['y_tail'], mass)
        sync()
        r['functional_apply'] = {'seconds': now() - t0, **gpu_mem(), 'b_single_mib': bf.numel() * 4 / 2 ** 20,
                                 'note': 'VDEN F_10202 trunk + untrained phi head (seed 13201): a timing / memory measurement only'}
        Bs_nat = Bs_f
        relS = be.relation(C.SCALAR, dev=DEV)
        Bs_s, Bt_s, _ = be.integrated_scalar_tables(model, gs, relS, s)
        r['functional_vs_scalar_tables'] = {'single_rel_l1': rel_l1(Bs_f[0], Bs_s), 'tail_rel_l1': rel_l1(Bt_f[0], Bt_s),
                                            'note': 'functional flight (spatially resolved sender / receiver) vs scalar flight, same trunk; not a parity check'}
        del relS
        torch.cuda.reset_peak_memory_stats()
        tabs = {'b_single': bf, 'tail': Bt_f[0], 'chart': ch}
        _ = be.frame(None, tabs, spp=1, seed=9500)                 # warm
        times = []; parts = []
        for j in range(5):
            sync(); t0 = now()
            fr = be.frame(None, tabs, spp=1, seed=9501 + j)
            times.append(now() - t0); parts.append(fr['timing'])
        tsc = []
        Bsum = (Bs_f[0] + Bt_f[0]).contiguous()
        for j in range(5):
            sync(); t0 = now(); be.frame(None, {'B': Bsum}, spp=1, seed=9501 + j); tsc.append(now() - t0)
        fs = be.frame(None, {'Bs': Bs_f[0], 'Bt': Bt_f[0]}, spp=1, seed=9501)
        r['frame_640x360_functional'] = {'wall_s': times, 'median_s': float(np.median(times)),
                                         'drjit_part_s': [q['drjit_launch_and_host_sums_s'] for q in parts], 'torch_readout_s': [q['torch_readout_s'] for q in parts],
                                         'scalar_table_frame_same_code_wall_s': tsc, 'scalar_median_s': float(np.median(tsc)),
                                         'note': 'eager Dr.Jit (no dr.freeze) + host float64 sums; GPU shared with other agents (contended, not a primary timing)',
                                         **gpu_mem(), 'HIGH_single_mean': float(fr['components']['HIGH_single'].mean()),
                                         'HIGH_single_scalar_table_mean_same_seed': float(fs['components']['HIGH_single'].mean()),
                                         'HIGH_tail_equal_split_table': bool(np.array_equal(fs['components']['HIGH_tail'], be.frame(None, tabs, spp=1, seed=9501)['components']['HIGH_tail']))}
        res['G_functional_cost'] = r
        save(); print('G done', flush=True)
    res['ledger_rows'] = len(be.ledger.rows)
    res['notes'] = {
        'chart_box': 'box = tangent-frame box of area-uniform samples PLUS the exact piece vertices (samples alone leave held-out points outside, see A_chart)',
        'deposit_hats': 'hr and sigma use h~ (hats renormalised over nodes with m_s > 0) / m_s: exact sum_s m_s sigma_s == s; sender / camera use raw hats',
        'probe_depth': 'sidecar traces kmax 2 (f2 column only); bitwise identical f2 per lane to kmax 5 (D_pointwise.truncation_kmax2_vs_kmax5)',
        'emit': 'EMIT = emitter.eval at the first camera hit (new LR3 component); the V0 camera does not see the light, so EMIT == 0 in V0 frames',
        'relation': 'hit / dbin of the relation are the stored geometry.npz values (recomputed rays equal them bitwise on this 5080 / Mitsuba 3.9.1)',
        'seeds': {'sidecar': f'item light seed + {SC_SEED_OFFSET}', 'contract_check': f'item light seed + {CHECK_SEED_OFFSET} (+1 for the null run)',
                  'chart': be.cfg['chart_seed'], 'holdout': be.cfg['holdout_seed'], 'mass': be.cfg['mass_seed']}}
    save()
    return res


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--stages', default='A,B,C,D,E,F,G')
    ap.add_argument('--out', default=str(OUT / 'dev' / 'lr3_132_selftest.json'))
    ap.add_argument('--write-relation', default=None, help='path: save the functional H2 relation (train132.save_relation format)')
    ap.add_argument('--write-sidecars', default=None, help='SPLIT:START:END item range (gen114a numbering)')
    ap.add_argument('--sidecar-root', default=str(OUT / 'sidecar_lr3'))
    ap.add_argument('--m', type=int, default=2)
    a = ap.parse_args()
    if a.write_relation:
        be = LR3Backend()
        rel = be.relation(H2_BASIS, dev=None, save=a.write_relation)
        print(json.dumps(rel.stats, indent=1, default=_json_default))
    if a.write_sidecars:
        be = LR3Backend()
        sp, i0, i1 = a.write_sidecars.split(':')
        for i in range(int(i0), int(i1)):
            ip = Path(be.data) / sp / f'g{i:03d}.npz'
            outp = Path(a.sidecar_root) / sp / f'g{i:03d}_pt132.npz'
            if outp.exists():
                continue
            w = be.write_sidecar(ip, outp, m=a.m)
            print('SIDECAR', sp, i, json.dumps({'s': w['timing']['total_s'], 'bytes': w['bytes']}), flush=True)
    if a.selftest:
        r = selftest(set(a.stages.split(',')), Path(a.out))
        print(json.dumps({k: v for k, v in r.items() if k not in ('versions', 'code_sha256')}, indent=1, default=_json_default)[:6000])
    sys.stdout.flush()
    os._exit(0)
