"""WL117 Living Room 3 runtime: the WL114A / WL114C ECRO transport (pt114a, unchanged statements) and model86 (unchanged weights) under
three execution organisations of the SAME checkpoint, estimator and representation.

  B1  reference execution = the WL114A / C evaluation path (eval114a / eval114c): eager Dr.Jit (Python re-tracing every launch),
      numpy host reductions (source bincount, per-launch frame accumulation), table torch -> host -> Dr.Jit, original model86 code.
  B2  shared optimised runtime before generator work: every Dr.Jit program (relation rays, source encoding, frame) wrapped in
      dr.freeze with the scene / tables / table B / seed as explicit inputs (WL101 rt101 organisation), GPU-resident relation state,
      GPU source reduction (float64 index_add), DLPack table hand-off, image kept on the GPU; generator = original model86 code.
  B3  B2 + gen117 (exact re-organised generator; optional CUDA-graph replay of geometry -> table and of source -> table).

Lifecycle operations (protocol wl117.json): init (cold), static frame (valid cached table), source update (re-encode the scene light,
cached geometry factors, apply, hand-off, frame), full recompute (same-geometry relation rays + source + generator + apply + hand-off +
frame; a cost diagnostic, NOT a geometry edit: LR3 has no edit in WL117).
"""
import json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import env117 as E  # noqa: E402  (selects the Mitsuba build)
mi, dr = E.mi, E.dr
EXP = HERE.parent
for d_ in ('ecro_lr3_114a', 'ecro86', 'ecro_lr3_102'):
    sys.path.insert(0, str(EXP / d_))
os.environ.pop('WL102_AREA_FLOOR', None)
import pt114a as P  # noqa: E402
assert P.mi is mi, 'pt114a must use the selected Mitsuba build'
import torch  # noqa: E402
import model86 as M  # noqa: E402
import gen117 as G  # noqa: E402

F, U, I32, U64 = E.F, E.U, E.I32, E.U64
NB, K, KAPPA, PSRC = P.NB, P.K, P.KAPPA, P.PSRC
DEV = torch.device('cuda')
REPO = EXP.parent
XML = os.environ.get('WL117_LR3_XML') or (str(Path.home() / 'TransGI-Reproduction-data' / 'scenes' / 'living-room-3' / 'scene_transgi.xml'))
DATA = Path(os.environ.get('WL117_LR3_DATA') or (REPO / 'results' / 'ecro_lr3_114a' / 'primary' / 'data'))
TABLE_KEYS = ('PTB', 'TV0', 'TE1', 'TE2', 'TCDF', 'TKEY', 'TOFF', 'TCNT', 'FOFF', 'FCLS', 'KEYS', 'KFRONT', 'KBACK', 'US', 'UP')


def now():
    return time.perf_counter()


class LR3:
    def __init__(self, ckpt, mode='B3', graph=True, res=(640, 360), xml=XML, data=DATA, gen_opts=None, timings=None):
        assert mode in ('B1', 'B2', 'B3')
        self.mode, self.graph = mode, (graph and mode == 'B3')
        self.T = timings if timings is not None else {}
        self.syncs = 0
        # Mitsuba >= 3.7 merges same-BSDF meshes by default (LR3: 25 -> 13 shapes); 3.6.4 (WL114A / C) kept the 25 XML shapes, whose
        # order defines the patch ids. optimize=False reproduces them (adapter compatibility; checked by T1).
        kw = {'optimize': False} if tuple(int(x) for x in mi.__version__.split('.')[:2]) >= (3, 7) else {}
        t = now(); self.scene = P.load_scene(xml, res, **kw); E.sync(); self.T['init_scene_load_ms'] = 1e3 * (now() - t)
        t = now(); self.ctx = P.Ctx(self.scene); E.sync(); self.T['init_patch_tables_host_ms'] = 1e3 * (now() - t)
        self.N = self.ctx.N
        self.L = P.SceneLights(64)
        self.W, self.H = self.scene.sensors()[0].film().crop_size()
        z = np.load(Path(data) / 'geometry.npz')
        self.npz = {k: z[k] for k in z.files}
        g = self.ctx.G
        self.geo_identity = {k: float(np.abs(np.asarray(a, np.float64) - self.npz[k]).max()) for k, a in
                             (('pc', g.PC), ('pn', g.PN), ('pt', g.PT), ('parea', g.PAREA))}
        self.geo_identity['pmat_equal'] = bool(np.array_equal(np.asarray(g.PMAT), self.npz['pmat']))
        self.geo_identity['N'] = int(self.N); self.geo_identity['shapes'] = len(self.ctx.meshes)
        t = now()
        mt = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=DEV)
        gs = M.GeoState.__new__(M.GeoState)
        gs.N = self.N
        gs.cen, gs.nrm, gs.tan, gs.area, gs.mat = mt(g.PC), mt(g.PN), mt(g.PT), mt(g.PAREA), mt(g.PMAT, torch.long)
        self.gs = gs
        self.model = M.ECRO().to(DEV)
        self.model.mat_states = torch.as_tensor(self.npz['rows'], device=DEV)
        self.model.load_state_dict(torch.load(ckpt, map_location=DEV)); self.model.eval()
        self.gen = G.Gen117(self.model, 'coarse', **(gen_opts or {})) if mode == 'B3' else None
        E.sync(); self.T['init_model_load_ms'] = 1e3 * (now() - t)
        if mode != 'B1':
            self._f_state = E.maybe_freeze(self._state_prog)
            self._f_source = E.maybe_freeze(self._source_prog)
            self._frames = {}
        self.f = None; self.B = None; self.Bd = None; self.s = None
        self.prog_full = self.prog_apply = None

    # ================================================================== frozen Dr.Jit programs (B2 / B3)
    def tabs(self):
        c = self.ctx
        return {**{k: getattr(c, k) for k in TABLE_KEYS}, 'ptrs': list(c.ptrs)}

    def _bind(self, scene, tab):
        c = self.ctx
        c.scene = scene
        for k in TABLE_KEYS:
            setattr(c, k, tab[k])
        c.ptrs = tab['ptrs']

    def _state_prog(self, scene, tab, ri):
        """pt114a.Ctx.state_rays statements (device outputs, no host conversion)."""
        self._bind(scene, tab)
        c = self.ctx
        pid = ri // K; k = ri % K
        ug = lambda j: dr.gather(F, c.US[j], ri)
        p, nn, (t, bv, n) = c.patch_point(pid, ug(0), ug(1))
        wl = c.dir_in_bin(k // KAPPA, ug(2), ug(3))
        w = t * wl.x + bv * wl.y + n * wl.z
        ok = dr.dot(w, nn) > 1e-3
        o = p + nn * 1e-4
        si = scene.ray_intersect(mi.Ray3f(o, w), ok)
        sid = c.shape_id(si)
        ph, bh = c.patch_bin(si, sid, -w)
        valid = ok & si.is_valid()
        hit = dr.select(valid & (ph >= 0), ph, I32(-1))
        return hit, I32(bh)

    def _source_prog(self, scene, tab):
        """pt114a.Ctx.source statements for SceneLights(m) (per-lane slot and RGB; reduction outside)."""
        self._bind(scene, tab)
        c = self.ctx
        m = self.L.m
        Np = self.N * PSRC * m
        lane = dr.arange(U, Np)
        pt_ = lane // m; pid = pt_ // PSRC
        p, nn, (t, bv, n) = c.patch_point(pid, dr.gather(F, c.UP[0], pt_), dr.gather(F, c.UP[1], pt_))
        rng = mi.PCG32(size=Np, initstate=mi.UInt64(7), initseq=mi.UInt64(0))
        it = dr.zeros(mi.Interaction3f, Np)
        it.p = p + nn * 1e-4; it.n = nn
        ds, ew = scene.sample_emitter_direction(it, mi.Point2f(rng.next_float32(), rng.next_float32()), True)
        cs = dr.dot(ds.d, nn)
        on = (ds.pdf > 0) & (cs > 1e-6)
        e = [dr.select(on, ch * cs, 0.0) for ch in (ew.x, ew.y, ew.z)]
        bn = c.bin_of(dr.dot(ds.d, t), dr.dot(ds.d, bv), dr.dot(ds.d, n))
        return I32(pid * NB + bn), e[0], e[1], e[2]

    def _frame_prog(self, scene, tab, Bd, sd, bb):
        """pt114a.Ctx.render inner launch (mode 'ecro', kmax 2) with the float32 per-pixel scatter of pt114a.accum."""
        self._bind(scene, tab)
        c = self.ctx
        n = self.W * self.H
        N = n * bb
        rng = mi.PCG32(size=N, initstate=sd, initseq=mi.UInt64(0))
        ray, pix, _ = c.gen_rays(bb, rng)
        out, _ = c.trace(ray, N, rng, sd, 'MI', 2, self.L, 'ecro', B=Bd)
        bufs = []
        for k_ in sorted(out):                                       # e10 e11 e12 e20 e21 e22 hl0 hl1 hl2
            buf = dr.zeros(F, n)
            dr.scatter_reduce(dr.ReduceOp.Add, buf, out[k_], pix)
            bufs.append(buf)
        return bufs

    # ================================================================== lifecycle components
    def relation_full(self):
        """All N * K relation rays -> (hit, dbin) long [N, K] on the GPU."""
        if self.mode == 'B1':
            hit, bh, _ = self.ctx.state_rays()
            return (torch.as_tensor(hit.astype(np.int64), device=DEV).view(self.N, K),
                    torch.as_tensor(bh.astype(np.int64), device=DEV).view(self.N, K))
        ri = dr.arange(U, self.N * K)
        out = self._f_state(self.scene, self.tabs(), ri)
        dr.eval(out); dr.sync_thread(); self.syncs += 1
        return out[0].torch().long().view(self.N, K), out[1].torch().long().view(self.N, K)

    def source(self):
        """[1, N, NB, 3] float32 on the GPU."""
        if self.mode == 'B1':
            return torch.as_tensor(self.ctx.source(self.L), device=DEV)[None]
        outs = self._f_source(self.scene, self.tabs())
        dr.eval(outs); dr.sync_thread(); self.syncs += 1
        slot = outs[0].torch().long()
        s = torch.zeros(self.N * NB, 3, dtype=torch.float64, device=DEV)
        for ch in range(3):
            s[:, ch].index_add_(0, slot, outs[1 + ch].torch().double())
        return (s / (PSRC * self.L.m)).float().view(1, self.N, NB, 3)

    def set_relation(self, hit, dbin):
        self.gs.hit, self.gs.dbin = hit, dbin

    def generate(self):
        """geometry-conditioned factors f (B1 / B2: model86 code; B3: gen117)."""
        with torch.no_grad():
            if self.mode == 'B3':
                return self.gen.factors(self.gs)
            return self.model.factors(self.gs)

    def apply(self, f, s):
        with torch.no_grad():
            if self.mode == 'B3':
                return self.gen.apply(f, self.gs, s)[0]
            return self.model.apply(f, self.gs, s)[0]

    def build_graphs(self, s):
        """B3 + graph: capture geometry -> factors -> table and source -> table (fixed shapes)."""
        gen, gs = self.gen, self.gs

        def full(hit, dbin, s):
            g2 = M.GeoState.__new__(M.GeoState)
            g2.N, g2.cen, g2.nrm, g2.tan, g2.area, g2.mat, g2.hit, g2.dbin = gs.N, gs.cen, gs.nrm, gs.tan, gs.area, gs.mat, hit, dbin
            c = gen.prepare(g2)
            f = gen.factors(g2, c)
            B = gen.apply(f, g2, s, c)[0].contiguous()
            return B, f['c'], f['a'], f['Q'], f['P'], c['gidx'], c['gw']
        self.prog_full = G.GraphProgram(full, {'hit': gs.hit, 'dbin': gs.dbin, 's': s})
        o = self.prog_full.out
        fref = {'c': o[1], 'a': o[2], 'Q': o[3], 'P': o[4]}
        cref = {'gidx': o[5], 'gw': o[6]}

        def app(s):
            return (gen.apply(fref, gs, s, cref)[0].contiguous(),)
        self.prog_apply = G.GraphProgram(app, {'s': s})
        self.f = fref

    def generate_apply_graph(self, hit, dbin, s):
        B = self.prog_full(hit=hit, dbin=dbin, s=s)[0]
        return B

    def apply_graph(self, s):
        return self.prog_apply(s=s)[0]

    def handoff(self, B):
        if self.mode == 'B1':
            Bn = B.detach().cpu().numpy().astype(np.float32)
            return P.fl(Bn)
        torch.cuda.synchronize(); self.syncs += 1               # torch stream -> Dr.Jit stream ordering
        return E.t2d(B.reshape(-1))

    def frame(self, Bd, spp, seed):
        """One frame at spp (one launch of spp lanes per pixel, seed * 1000003 + 0). Returns the final RGB image e1 + e2 + hl
        (sum over spp) on the GPU (B2 / B3) or the host dict of pt114a.render (B1)."""
        if self.mode == 'B1':
            acc, _ = self.ctx.render(self.L, spp, seed, 'ecro', B=Bd, b=spp)
            return acc
        key = int(spp)
        if key not in self._frames:
            self._frames[key] = E.maybe_freeze(lambda scene, tab, Bd, sd: self._frame_prog(scene, tab, Bd, sd, key))
        out = self._frames[key](self.scene, self.tabs(), Bd, dr.opaque(mi.UInt64, seed * 1000003))
        dr.eval(out); dr.sync_thread(); self.syncs += 1
        comp = torch.stack([o.torch() for o in out])                # [9, W*H] float32, keys sorted
        img = (comp[0:3] + comp[3:6] + comp[6:9]).t().reshape(self.H, self.W, 3)
        return img, comp

    def readout(self, Bd, spp, seed, b=4):
        """Converged readout with pt114a.render's launch decomposition (launch k: seed * 1000003 + k, b spp each); float64 sums.
        Returns {e1, e2, hl: [H, W, 3] float32 means} like pt114a.pack."""
        if self.mode == 'B1':
            acc, _ = self.ctx.render(self.L, spp, seed, 'ecro', B=Bd, b=b)
            return P.pack(acc, self.W, self.H, spp)
        key = ('hq', b)
        if key not in self._frames:
            self._frames[key] = E.maybe_freeze(lambda scene, tab, Bd, sd: self._frame_prog(scene, tab, Bd, sd, b))
        acc = None
        for k_ in range(spp // b):
            out = self._frames[key](self.scene, self.tabs(), Bd, dr.opaque(mi.UInt64, seed * 1000003 + k_))
            dr.eval(out); dr.sync_thread()
            t = torch.stack([o.torch().double() for o in out])
            acc = t if acc is None else acc + t
        a = (acc / spp).float().cpu().numpy()
        return {nm: np.stack([a[3 * i + ch].reshape(self.H, self.W) for ch in range(3)], -1) for i, nm in enumerate(('e1', 'e2', 'hl'))}

    # ================================================================== lifecycle operations (timed by the caller)
    def init_state(self, use_npz_relation=True):
        """First valid table: relation (stored WL114A rays by default, exactly as eval114c; recomputed otherwise), source, factors,
        table. Component times go to self.T (cold, includes freeze recordings / graph capture)."""
        T = self.T
        t = now()
        if use_npz_relation:
            hit = torch.as_tensor(self.npz['hit'].astype(np.int64), device=DEV).view(self.N, K)
            dbin = torch.as_tensor(self.npz['dbin'].astype(np.int64), device=DEV).view(self.N, K)
        else:
            hit, dbin = self.relation_full()
        self.set_relation(hit, dbin); E.sync(); T['init_relation_ms'] = 1e3 * (now() - t)
        t = now(); self.s = self.source(); E.sync(); T['init_source_ms'] = 1e3 * (now() - t)
        t = now()
        if self.graph:
            self.build_graphs(self.s)
            self.B = self.generate_apply_graph(hit, dbin, self.s)
        else:
            self.f = self.generate()
            self.B = self.apply(self.f, self.s)
        E.sync(); T['init_generator_and_table_ms'] = 1e3 * (now() - t)
        t = now(); self.Bd = self.handoff(self.B); E.sync(); T['init_handoff_ms'] = 1e3 * (now() - t)
        return self.B

    def op_static(self, spp, seed):
        return self.frame(self.Bd, spp, seed)

    def op_source_update(self, spp, seed):
        s = self.source()
        if self.graph:
            B = self.apply_graph(s)
        else:
            B = self.apply(self.f, s)
        Bd = self.handoff(B)
        return self.frame(Bd, spp, seed)

    def op_full_recompute(self, spp, seed):
        hit, dbin = self.relation_full()
        self.set_relation(hit, dbin)
        s = self.source()
        if self.graph:
            B = self.generate_apply_graph(hit, dbin, s)
        else:
            f = self.generate()
            B = self.apply(f, s)
        Bd = self.handoff(B)
        return self.frame(Bd, spp, seed)
