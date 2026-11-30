"""WL117 F3: WL113 / WL114 / WL115 SSS sphere room (fixture F0, N = 1,270) with the coarse OB1, dense 4 x 4 B1 and CAR-16 CAR1 checkpoints,
on either stack:
  * Mitsuba 3.5.1 / Dr.Jit 0.4.6 (original WL115 cost115 stack; RT117_REP_STACK=orig): B1 reference only (eager, host tables);
  * Mitsuba >= 3.7 / Dr.Jit >= 1.1 through rt101's environment and shims (RT117_REP_STACK=new), plus pt100.Ctx.sss_walk replaced by
    rt101.RT.sss_walk (dr.while_loop, same statements and RNG order): B1-on-new-stack, and B3 = gen117 generator + GPU table assembly +
    frozen static frame (prefix2 + 'pc' lookup, the tracer115.readout_multi statements, 0.4.6 PCG seeding as rt101).
Not ported (recorded as a compatibility limit, class D): an in-place sphere edit. tracer112 / pt86 bake the sphere centre into traced
code as Python constants, so a frozen program recorded for one sphere position would replay stale constants after a sphere edit; the
edit path therefore rebuilds the context (as cost115) and runs its Dr.Jit programs eagerly on the new stack.
"""
import os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
STACK = os.environ.get('RT117_REP_STACK', 'new')
if STACK == 'new':
    sys.path.insert(0, str(EXP / 'ecro_dyn101'))
    import rt101 as R101  # noqa: E402  (Mitsuba >= 3.7 + shims)
    import pt100 as _pt100  # noqa: E402
    _pt100.Ctx.sss_walk = R101.RT.sss_walk          # mi.Loop -> dr.while_loop (rt101, same statements)
for d_ in (HERE, EXP / 'ecro_sr115', EXP / 'ecro_fd114', EXP / 'ecro_sss113', EXP / 'ecro_sss112', EXP / 'ecro86', EXP / 'ecro_material100'):
    sys.path.insert(0, str(d_))
import torch  # noqa: E402
import common115 as C  # noqa: E402
import tracer115 as T  # noqa: E402
import candidate115 as CA  # noqa: E402
import geomdesc115 as GD  # noqa: E402
import model86 as M  # noqa: E402
import model113 as M3  # noqa: E402
import model115 as MC  # noqa: E402
import gen117 as G  # noqa: E402

PT, dr, mi = T.PT, T.dr, T.mi
F, U = T.F, T.U
NB = T.NB
DEV = torch.device('cuda')
ARMS = {'OB1': (C.WL114_ROOT / 'stageC' / 'OB1' / 'model.pt', 'coarse'), 'B1': (C.WL114_ROOT / 'stageC' / 'B1' / 'model.pt', 'dense'),
        'CAR1': (EXP.parent / 'results' / 'ecro_sr115' / 'primary' / 'stageC' / 'CAR1' / 'model.pt', 'car')}
CIM = CA.child_index_maps()                      # [16 cells, 16 children] -> fine 16 x 16 sub index


def _dr_attrs(obj):
    """{name: Dr.Jit array or list of Dr.Jit arrays} among an object's attributes."""
    out = {}
    for k, v in vars(obj).items():
        if k.startswith('_'):
            continue
        if dr.is_array_v(v) or (isinstance(v, list) and v and all(dr.is_array_v(x) for x in v)):
            out[k] = v
    return out


def sync():
    dr.sync_thread(); torch.cuda.synchronize()


def load_model(arm):
    path, kind = ARMS[arm]
    model = {'coarse': M.ECRO, 'dense': M3.ECROL4, 'car': MC.ECROCAR}[kind]().to(DEV)
    model.mat_states = torch.as_tensor(T.C100.materials('sss'), device=DEV)
    model.load_state_dict(torch.load(path, map_location=DEV)); model.eval()
    return model, kind


class Rep:
    """One geometry state of the F0 fixture for one arm (cost115.prepare statements), plus B3 execution helpers."""

    def __init__(self, geom, model, kind, light, timings=None):
        T_ = timings if timings is not None else {}
        self.model, self.kind, self.light = model, kind, light
        t = time.perf_counter(); self.ctx = ctx = T.Ctx115(geom, 'C'); sync(); T_['context_build_ms'] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter(); hit, bn, _ = ctx.state_rays(); sync(); T_['relation_rays_ms'] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter(); self.gs = gs = M.GeoState(ctx.G, hit, bn, DEV); sync(); T_['geostate_upload_ms'] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter(); self.src = torch.as_tensor(ctx.source(light), device=DEV).unsqueeze(0); sync(); T_['source_ms'] = 1e3 * (time.perf_counter() - t)
        self.extra = {}
        if kind != 'coarse':
            t = time.perf_counter()
            gs.sup = torch.arange(ctx.N, device=DEV); gs.desc = torch.as_tensor(ctx.vhs(), device=DEV)
            sync(); T_['dense_descriptors_ms'] = 1e3 * (time.perf_counter() - t)
        if kind == 'car':
            t = time.perf_counter(); w, pids, m = CA.support(ctx); sync(); T_['car_support_ms'] = 1e3 * (time.perf_counter() - t)
            t = time.perf_counter()
            cd = np.concatenate([GD.vhs_k(ctx, 16, pids), GD.prox_other(ctx, 16, pids=pids, ells=(CA.ELL,))], -1)
            loc = -np.ones(ctx.N, np.int64); loc[pids] = np.arange(len(pids)); ap, asub = np.nonzero(w > 0)
            gs.act_pid = torch.as_tensor(ap, device=DEV); gs.act_sub = torch.as_tensor(asub, device=DEV)
            gs.cdesc = torch.as_tensor(cd[loc[ap][:, None], CIM[asub]], device=DEV)
            sync(); T_['car_child_descriptors_ms'] = 1e3 * (time.perf_counter() - t)
            self.extra = {'w': w, 'pids': pids, 'ap': ap, 'asub': asub, 'loc': loc}
        self.T = T_

    # ---------------------------------------------------------------- generator (B1: model code; B3: gen117)
    def generate_b1(self):
        m, gs, s = self.model, self.gs, self.src
        with torch.no_grad():
            f = m.factors(gs)
            if self.kind == 'coarse':
                return m.apply(f, gs, s), None, None
            if self.kind == 'dense':
                B, Bs = m.outputs(f, gs, s); return B, Bs, None
            return m.outputs_car(f, gs, s)

    def generate_b3(self, gen):
        f = gen.factors(self.gs)
        return gen.outputs(f, self.gs, self.src)

    # ---------------------------------------------------------------- readout tables
    def table_b1(self, outs):
        """cost115's host assembly ('pc' representation) -> rep dict with Dr.Jit arrays."""
        B, Bs, Bc = outs
        if self.kind == 'coarse':
            return T.pc_uniform(np.repeat(B[0].float().cpu().numpy()[:, None], 16, 1), 4)
        if self.kind == 'dense':
            return T.pc_uniform(Bs[0].float().cpu().numpy(), 4)
        ex = self.extra
        T4 = Bs[0].float().cpu().numpy(); T16 = T.upsample(T4[ex['pids']], 4, 16).copy(); bc = Bc[0].float().cpu().numpy()
        for a_, (p, s_) in enumerate(zip(ex['ap'], ex['asub'])):
            T16[ex['loc'][p], CIM[s_]] = bc[a_]
        return CA.rep(T4, T16, ex['w'], ex['pids'])

    def table_meta_b3(self):
        """Geometry-dependent 'pc' layout (Kp, offsets) and torch gather maps (built once per geometry state)."""
        N = self.ctx.N
        if self.kind != 'car':
            Kp = np.full(N, 4, np.uint32); pids = np.zeros(0, np.int64)
        else:
            Kp = np.full(N, 4, np.uint32); pids = self.extra['pids']; Kp[pids] = 16
        sizes = Kp.astype(np.int64) ** 2 * NB
        off = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
        meta = {'Kp': U(Kp), 'off': U(off.astype(np.uint32)), 'total': int(sizes.sum()), 'off_t': torch.as_tensor(off, device=DEV),
                'pids': torch.as_tensor(pids, device=DEV)}
        if self.kind == 'car':
            ex = self.extra
            up = torch.as_tensor(np.repeat(np.repeat(np.arange(16).reshape(4, 4), 4, 0), 4, 1).reshape(-1), device=DEV)   # fine k -> cell
            meta['up'] = up
            meta['w16'] = torch.as_tensor(ex['w'], device=DEV)[meta['pids']][:, up]                                     # [P, 256]
            meta['ch_rows'] = torch.as_tensor(ex['loc'][ex['ap']], device=DEV)
            meta['ch_cols'] = torch.as_tensor(CIM[ex['asub']], device=DEV)                                             # [A, 16]
            cpu_coarse = np.ones(N, bool); cpu_coarse[pids] = False
            meta['coarse_pids'] = torch.as_tensor(np.flatnonzero(cpu_coarse), device=DEV)
        self.meta = meta
        return meta

    def table_b3(self, outs, meta):
        """GPU assembly of the same 'pc' table (identical float32 operations as cost115 / candidate115.blend_patch)."""
        B, Bs, Bc = outs
        N = self.ctx.N
        if self.kind == 'coarse':
            flat = B[0].unsqueeze(1).expand(N, 16, NB, 3).reshape(-1)
        elif self.kind == 'dense':
            flat = Bs[0].reshape(-1)
        else:
            T4 = Bs[0]                                                         # [N, 16, NB, 3]
            pids = meta['pids']
            upT = T4[pids][:, meta['up']]                                      # [P, 256, NB, 3] exact broadcast (T.upsample)
            T16 = upT.clone()
            T16[meta['ch_rows'].view(-1, 1), meta['ch_cols']] = Bc[0]
            w16 = meta['w16'].view(len(pids), 256, 1, 1)
            fine = (1.0 - w16) * upT + w16 * T16
            flat = torch.empty(meta['total'] * 3, device=DEV)                 # offsets count (sub-cell, bin) entries of 3 floats
            cp = meta['coarse_pids']
            base = meta['off_t'][cp].view(-1, 1) * 3 + torch.arange(16 * NB * 3, device=DEV).view(1, -1)
            flat[base.view(-1)] = T4[cp].reshape(len(cp), -1).reshape(-1)
            basef = meta['off_t'][pids].view(-1, 1) * 3 + torch.arange(256 * NB * 3, device=DEV).view(1, -1)
            flat[basef.view(-1)] = fine.reshape(len(pids), -1).reshape(-1)
        return flat.contiguous()

    # ---------------------------------------------------------------- frames
    def frame_b1(self, rep, cam, res, spp, seed):
        return self.ctx.readout_multi(self.light, cam, res, spp, seed, {'x': rep}, b=spp)

    def _tabs(self):
        """Every Dr.Jit array the tracer reads (context and material tables, resident closure table): explicit frozen-function inputs
        (rt101 precedent; a closure-captured device array cannot be recorded)."""
        return {'ctx': _dr_attrs(self.ctx), 'mats': _dr_attrs(self.ctx.mats), 'CLF': self._CLF}

    def _bind(self, tab):
        for k, v in tab['ctx'].items():
            setattr(self.ctx, k, v)
        for k, v in tab['mats'].items():
            setattr(self.ctx.mats, k, v)
        R101._CL['flat'] = tab['CLF']

    def _frame_prog(self, scene, tab, lp, Kp, off, Tt, sd, cam_res_spp):
        cam, res, spp = cam_res_spp
        ctx = self.ctx
        ctx.scene = scene
        self._bind(tab)
        lt = ctx._lt
        lt.pos, lt.rgb, lt.axis, lt.cc = list(lp['pos']), list(lp['rgb']), list(lp['axis']), list(lp['cc'])
        n = res * res; N = n * spp
        rng = R101.pcg_046(N, sd, mi.UInt64(0))
        ray, pix = PT.gen_rays(cam, res, spp, rng)
        out, cap = ctx.prefix2(ray, rng, lt)
        val = ctx.lookup({'kind': 'pc', 'Kp': Kp, 'off': off, 'T': Tt}, cap)
        th, act = cap['thr'], cap['act']
        vals = dict(out)
        for c, (tc, vc) in enumerate(zip((th.x, th.y, th.z), val)):
            vals[f'x|{c}'] = dr.select(act, tc * vc, 0.)
        keys = sorted(vals)
        bufs = []
        for k_ in keys:
            buf = dr.zeros(F, n)
            dr.scatter_reduce(dr.ReduceOp.Add, buf, vals[k_], pix)
            bufs.append(buf)
        return bufs

    def frame_b3(self, Tt, cam, res, spp, seed):
        """Frozen frame (static geometry of this context). Tt: Dr.Jit Float table (DLPack view of the GPU-assembled table)."""
        if not hasattr(self, '_frames'):
            self._frames = {}
            self.ctx._lt = self.light
            st = PT.CD.expand_state(np.atleast_2d(np.asarray(self.ctx.mats.states, np.float32)))
            self._CLF = F(np.ascontiguousarray(st.T).ravel()); dr.eval(self._CLF)
            R101._CL.update(states=self.ctx.mats.states, flat=self._CLF, M=st.shape[0], W=st.shape[1])
        key = (res, spp)
        if key not in self._frames:
            cam_c = dict(cam)
            self._frames[key] = R101.maybe_freeze(lambda scene, tab, lp, Kp, off, Tt, sd: self._frame_prog(scene, tab, lp, Kp, off, Tt, sd, (cam_c, res, spp)))
        lt = self.light
        lp = {'pos': list(lt.pos), 'rgb': list(lt.rgb), 'axis': list(lt.axis), 'cc': list(lt.cc)}
        out = self._frames[key](self.ctx.scene, self._tabs(), lp, self.meta['Kp'], self.meta['off'], Tt, dr.opaque(mi.UInt64, seed * 1000003))
        dr.eval(out); dr.sync_thread()
        return out
