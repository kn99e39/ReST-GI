"""WL129 GPU context: pt114a.Ctx (unchanged statements for sampling, bins, state rays, NEE, BSDF) with a carrier-specific patch
lookup and rigid object poses.

  kind 'B0': pt114a.Ctx itself on mesh102.MeshGeom of the posed geometry (historical baseline, rebuilt per pose).
  kind 'B1': B0's T0 support; lookup = the B0 key at the hit's object-frame position x_o = R^T (x - t).
  kind 'A1': adaptive partition; lookup = triangle fast path, else tree traversal on (x_o, object-frame face normal).
Front / back side, the -1 'no patch' convention and every transport statement are pt114a's.

Poses are applied to the Mitsuba scene (vertex positions and vertex normals of moved shapes, scene-level parameter update), and
the world view of the carrier tables is set with the same poses.
"""
import numpy as np

import carrier129 as C
import common129 as CM

P = CM.gpu_stack()
mi, dr = P.mi, P.dr
F, U, I32, F64 = P.F, P.U, P.I32, P.F64
fl = P.fl


class ScenePoser:
    """Rigid object poses on a loaded scene (object frame = T0 as loaded)."""

    def __init__(self, scene, objs):
        self.scene, self.objs = scene, objs
        self.params = mi.traverse(scene)
        self.shapes = list(scene.shapes())
        self.keys = {}
        for k, o in enumerate(objs):
            kp = f'{o.sid}.vertex_positions'
            self.keys[k] = (kp if kp in self.params else None,
                            f'{o.sid}.vertex_normals' if f'{o.sid}.vertex_normals' in self.params else None)
        self.poses = C.identity_poses(len(objs))

    def movable(self, k):
        return self.keys[k][0] is not None

    def set(self, poses):
        changed = False
        for k, ((R, t), (R0, t0)) in enumerate(zip(poses, self.poses)):
            if np.array_equal(R, R0) and np.array_equal(t, t0):
                continue
            kp, kn = self.keys[k]
            assert kp is not None, f'object {self.objs[k].sid} has no scene-level key: cannot be moved'
            o = self.objs[k]
            self.params[kp] = mi.Float(np.ascontiguousarray((o.V @ R.T + t).astype(np.float32).ravel()))
            if kn is not None and o.VN is not None:
                self.params[kn] = mi.Float(np.ascontiguousarray((o.VN @ R.T).astype(np.float32).ravel()))
            changed = True
        if changed:
            self.params.update()
        self.poses = [(np.array(R), np.array(t)) for R, t in poses]


class Ctx129(P.Ctx):
    def __init__(self, scene, objs, carrier, kind, table_seed=None):
        self.kind = kind
        self.objs = objs
        self.carrier = carrier
        self.poser = ScenePoser(scene, objs)
        g = carrier.geom if kind == 'B0' else _GeomView(carrier.tab)
        super().__init__(scene, geom=g, table_seed=table_seed)
        self._set_lookup(self.poser.poses)

    # -------------------------------------------------------------- poses
    def set_poses(self, poses):
        self.poser.set(poses)
        if self.kind == 'B0':                 # historical rule on the posed mesh exactly as Mitsuba holds it (float32 vertices)
            b0 = C.B0.__new__(C.B0)
            b0.geom = P.MG.MeshGeom(P.MG.mesh_arrays(self.scene, mi))
            self.carrier = b0
            self.set_tables(b0.geom)
        else:
            self.set_tables(_GeomView(C.transform_tables(self.carrier.tab, self.objs, poses)))
        self._set_lookup(poses)

    def _set_lookup(self, poses):
        no = len(self.objs)
        Rt = np.zeros((no, 12), np.float32)
        for k, (R, t) in enumerate(poses):
            Rt[k, :9] = R.T.ravel(); Rt[k, 9:] = t
        self.RT = fl(Rt)
        tri_off = np.concatenate([[0], np.cumsum([len(o.F) for o in self.objs])[:-1]])
        self.FOFF = U(tri_off.astype(np.uint32))
        if self.kind == 'B1':
            g = self.carrier.geom
            self.FCLS = U(g.FACE_CLS.astype(np.uint32))
            self.KEYS = U(g.KEYS.astype(np.uint32)); self.NKEYS = len(g.KEYS)
            self.KFRONT = I32(g.KFRONT.astype(np.int32)); self.KBACK = I32(g.KBACK.astype(np.int32))
            self.CMIN = [int(v) for v in g.CMIN]; self.CDIM = [int(v) for v in g.CDIM]; self.CELL = float(g.cell)
        elif self.kind == 'A1':
            a = self.carrier
            self.TRI_GROUP = I32(a.TRI_GROUP.astype(np.int32))
            self.TRI_N = fl(a.fn_all.astype(np.float32))
            self.NT = I32(a.NODE_TYPE); self.NA = fl(a.NODE_A.astype(np.float32)); self.NBB = fl(a.NODE_B.astype(np.float32))
            self.NL = I32(a.NODE_L); self.NR = I32(a.NODE_R); self.NG = I32(a.NODE_G)
            self.ROOT = I32(a.ROOT)
            self.G2P = I32(a.tab.G2P.astype(np.int32).ravel())
            self.DEPTH = a.MAXDEPTH + 1
        dr.eval(self.RT, self.FOFF)

    def to_object(self, sid, p):
        g = lambda k: dr.gather(F, self.RT, sid * 12 + k)
        q = p - mi.Point3f(g(9), g(10), g(11))
        return mi.Point3f(g(0) * q.x + g(1) * q.y + g(2) * q.z, g(3) * q.x + g(4) * q.y + g(5) * q.z,
                          g(6) * q.x + g(7) * q.y + g(8) * q.z)

    # -------------------------------------------------------------- lookup
    def patch_of(self, si, sid, w):
        if self.kind == 'B0':
            return super().patch_of(si, sid, w)
        hv = si.is_valid()
        tri = dr.gather(U, self.FOFF, sid, hv) + si.prim_index
        x = self.to_object(sid, si.p)
        front = dr.dot(si.n, w) > 0
        if self.kind == 'B1':
            cls = dr.gather(U, self.FCLS, tri, hv)
            c0 = [I32(dr.floor(x[a] * (1.0 / self.CELL))) - self.CMIN[a] for a in range(3)]
            ax = cls // 2
            found = mi.Bool(False); idx = U(0)
            for dz in (0, -1, 1):
                c = [c0[a] + dr.select(ax == a, I32(dz), I32(0)) for a in range(3)]
                inside = (c[0] >= 0) & (c[1] >= 0) & (c[2] >= 0) & (c[0] < self.CDIM[0]) & (c[1] < self.CDIM[1]) & (c[2] < self.CDIM[2])
                code = ((sid * 6 + cls) * self.CDIM[0] + U(dr.maximum(c[0], 0))) * (self.CDIM[1] * self.CDIM[2]) \
                    + U(dr.maximum(c[1], 0)) * self.CDIM[2] + U(dr.maximum(c[2], 0))
                i_ = dr.binary_search(0, self.NKEYS - 1, lambda i: dr.gather(U, self.KEYS, i) < code)
                hit_ = hv & inside & (dr.gather(U, self.KEYS, i_) == code) & ~found
                idx = dr.select(hit_, i_, idx); found |= hit_
            pid = dr.select(front, dr.gather(I32, self.KFRONT, idx, found), dr.gather(I32, self.KBACK, idx, found))
            return dr.select(found, pid, I32(-1)), front
        # A1
        grp = dr.gather(I32, self.TRI_GROUP, tri, hv)
        need = hv & (grp < 0)
        node = dr.gather(I32, self.ROOT, sid, need)
        gn = lambda k: dr.gather(F, self.TRI_N, tri * 3 + k, need)
        nx, ny, nz = gn(0), gn(1), gn(2)
        for _ in range(self.DEPTH):
            t = dr.gather(I32, self.NT, node, need)
            inner = need & (t > 0)
            ga = lambda k: dr.gather(F, self.NA, node * 3 + k, inner)
            ax, ay, az = ga(0), ga(1), ga(2)
            v = dr.select(t == 1, x.x * ax + x.y * ay + x.z * az, nx * ax + ny * ay + nz * az)
            go = v >= dr.gather(F, self.NBB, node, inner)
            nxt = dr.select(go, dr.gather(I32, self.NR, node, inner), dr.gather(I32, self.NL, node, inner))
            node = dr.select(inner, nxt, node)
        grp = dr.select(need, dr.gather(I32, self.NG, node, need), grp)
        ok = hv & (grp >= 0)
        pid = dr.gather(I32, self.G2P, U(dr.maximum(grp, 0)) * 2 + dr.select(front, U(0), U(1)), ok)
        return dr.select(ok, pid, I32(-1)), front


class _GeomView:
    """Adapter giving pt114a.Ctx.set_tables the fields it reads (lookup fields are replaced by Ctx129._set_lookup)."""

    def __init__(self, tab):
        self.N = tab.N
        for k in ('PC', 'PN', 'PT', 'PB', 'PAREA', 'T_V0', 'T_E1', 'T_E2', 'T_CDF', 'P_TOFF', 'P_TCNT'):
            setattr(self, k, getattr(tab, k))
        # pt114a.set_tables reads these; Ctx129._set_lookup overrides them for B1 / A1
        self.FACE_CLS = getattr(tab, 'FACE_CLS', np.zeros(1, np.int64))
        self.KEYS = getattr(tab, 'KEYS', np.zeros(1, np.int64))
        self.KFRONT = getattr(tab, 'KFRONT', np.full(1, -1, np.int64)); self.KBACK = getattr(tab, 'KBACK', np.full(1, -1, np.int64))
        self.CMIN = getattr(tab, 'CMIN', np.zeros(3, np.int64)); self.CDIM = getattr(tab, 'CDIM', np.ones(3, np.int64))
        self.cell = getattr(tab, 'cell', C.CELL)


# ---------------------------------------------------------------------------------------------------------------- probes
def coupling_length(scene, so, sx, sn, objs, cfg, seed=129002, chunk=1 << 21):
    """Source-independent coupling length per sample and side: harmonic mean of the hit distances of cfg.ell_rays cosine-distributed
    rays (misses = ell_max), distances clamped to [ell_min, ell_max]. Computed on the T0 scene."""
    K = cfg.ell_rays
    out = {}
    n = len(sx)
    for side in (1, -1):
        has = np.array([side in objs[k].sides for k in range(len(objs))])[so]
        sns = sn * side
        e = np.full(n, cfg.ell_max)
        idx = np.nonzero(has)[0]
        for c0 in range(0, len(idx), max(1, chunk // K)):
            ii = idx[c0:c0 + max(1, chunk // K)]
            m = len(ii)
            lane = dr.arange(U, m * K)
            rng = mi.PCG32(size=m * K, initstate=dr.opaque(mi.UInt64, seed + side + 7 * c0), initseq=mi.UInt64(0))
            s = lane // K
            g = lambda arr, k: dr.gather(F, fl(arr[ii]), s * 3 + k)
            nn = mi.Vector3f(g(sns, 0), g(sns, 1), g(sns, 2))
            o = mi.Point3f(g(sx, 0), g(sx, 1), g(sx, 2)) + nn * 1e-4
            d = mi.warp.square_to_cosine_hemisphere(mi.Point2f(rng.next_float32(), rng.next_float32()))
            fr = mi.Frame3f(nn)
            si = scene.ray_intersect(mi.Ray3f(o, fr.to_world(d)))
            t = dr.select(si.is_valid(), si.t, cfg.ell_max)
            t = dr.clamp(t, cfg.ell_min, cfg.ell_max)
            inv = np.asarray(1.0 / t, np.float64).reshape(m, K)
            e[ii] = K / inv.sum(1)
        out[side] = e
    return out
