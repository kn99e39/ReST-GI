"""WL118 arm A (token-gated head reuse) executed eagerly on a sequence of actual geometry states, with fresh full recompute F and the
per-edit stale control S computed alongside (untimed for quality; GPU-event timing of the generator for the SSS path).

Arm A (frozen contract, protocol wl118_bcd.json):
  * relation, prepare (form factors, gather cache) and the complete token pass are recomputed EXACTLY for every geometry state
    (E1 invariant inputs cached);
  * per patch: rel = ||t - t_ref|| / ||t_ref||, where t_ref is the token at which that patch's resident heads were last evaluated
    (not the previous frame: no drift accumulation through chained small changes);
  * heads (c, a, Q, P; a_sub; a_ch) are re-evaluated on the patches with rel > tau, on patches whose a_sub descriptor changed (dense /
    car), and on CAR-16 cells that are new or whose descriptors changed or whose parent patch is re-evaluated; their t_ref is updated;
    every other resident head row is reused;
  * if more than phi * N patches are selected, or at the first state, all heads are re-evaluated (full refresh path);
  * apply / outputs are gen117's on the resident factors with the CURRENT relation, gather cache and source (exact, source linear,
    non-negative by construction).
  python simA118.py s86 <workload> <tau> OUT_JSON [--scale=s] [--phi=1.0] [--frames=1]
  python simA118.py sss <sequence> <arm> <tau> OUT_JSON [--phi=1.0]
"""
import hashlib, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(EXP / 'ecro_rt117')); sys.path.insert(0, str(EXP / 'ecro_dyn101'))
mode = sys.argv[1] if __name__ == '__main__' else None          # imported as a module (refcmp118): the importer owns the stack
opt = {a.split('=')[0]: a.split('=')[1] for a in sys.argv[2:] if a.startswith('--') and '=' in a} if mode else {}
pos = [a for a in sys.argv[2:] if not a.startswith('--')] if mode else []
if mode == 's86':
    os.environ['FREEZE'] = '1'
    import seq101 as Q  # noqa: E402
    import rt117_sss as RS  # noqa: E402
    R = RS.R
elif mode == 'sss':
    import rt117_rep as RP  # noqa: E402
import torch  # noqa: E402
import gen117 as G  # noqa: E402
import gen118 as G8  # noqa: E402
import common118 as CM  # noqa: E402


class ArmA:
    def __init__(self, gen, tau, phi):
        self.gen, self.tau, self.phi = gen, tau, phi
        self.F = None; self.t_ref = None; self.prev_gs = None
        self.cells = None                                    # CAR: dict (pid*16+sub) -> row of resident a_ch

    @torch.no_grad()
    def step(self, gs, s):
        gen = self.gen
        if not gen.invariants_valid(gs):
            gen.set_invariants(gs)
        c = gen.prepare(gs)
        t = gen.tokens(gs, c)
        N = gs.N
        info = {}
        if self.F is None:
            sel = torch.ones(N, dtype=torch.bool, device=t.device)
        else:
            sel = G8.Gen118.token_change(t, self.t_ref) > self.tau
            if gen.kind in ('dense', 'car'):
                sel |= (gs.desc != self.prev_gs.desc).flatten(1).any(1)
        n = int(sel.sum())
        full = self.F is None or n > self.phi * N
        info['selected'] = n; info['full_refresh'] = bool(full)
        if full:
            f = CM.heads(gen, t, gs)
            self.F = {k: v.clone() for k, v in f.items() if k != 'a_ch'}
            self.t_ref = t.clone()
            if 'a_ch' in f:
                self.F['a_ch'] = f['a_ch'].clone()
            info['rows'] = N
        elif n:
            idx = torch.nonzero(sel)[:, 0]
            rows = gen.heads_rows(t, idx, gs)
            G8.Gen118.scatter_rows(self.F, rows, idx)
            self.t_ref.index_copy_(0, idx, t.index_select(0, idx))
            info['rows'] = n
        else:
            info['rows'] = 0
        if gen.kind == 'car' and gs.act_pid.numel():
            info['child_rows'] = self._children(gs, t, sel, full)
        self.prev_gs = CM_snap(gs)
        out = gen.outputs(self.F, gs, s, c)
        return out, info

    def _children(self, gs, t, sel, full):
        """resident a_ch for the CURRENT active set: reuse rows of unchanged cells, evaluate new / changed / parent-selected cells."""
        gen = self.gen
        key = gs.act_pid * 16 + gs.act_sub
        if full or self.cells is None:
            if not full:
                self.F['a_ch'] = gen.heads_child(t, gs)
            self.cells = {'key': key.clone(), 'cdesc': gs.cdesc.clone(), 'desc': gs.desc[gs.act_pid, gs.act_sub].clone()}
            return int(key.numel())
        old = self.cells
        pos = torch.full((gs.N * 16,), -1, dtype=torch.long, device=key.device)
        pos[old['key']] = torch.arange(old['key'].numel(), device=key.device)
        po = pos[key]
        same = po >= 0
        ok = same.clone()
        ok[same] = (gs.cdesc[same] == old['cdesc'][po[same]]).flatten(1).all(1) & (gs.desc[gs.act_pid[same], gs.act_sub[same]] == old['desc'][po[same]]).all(1)
        need = ~ok | sel[gs.act_pid]
        new = torch.empty((key.numel(),) + tuple(self.F['a_ch'].shape[1:]), device=key.device)
        keep = ~need
        new[keep] = self.F['a_ch'][po[keep]]
        if need.any():
            ii = torch.nonzero(need)[:, 0]
            g2 = type('S', (), {})()
            g2.act_pid, g2.act_sub, g2.cdesc, g2.desc = gs.act_pid[ii], gs.act_sub[ii], gs.cdesc[ii], gs.desc
            new[ii] = gen.heads_child(t, g2)
        self.F['a_ch'] = new
        self.cells = {'key': key.clone(), 'cdesc': gs.cdesc.clone(), 'desc': gs.desc[gs.act_pid, gs.act_sub].clone()}
        return int(need.sum())


def CM_snap(gs):
    o = type('GS', (), {})()
    for k in ('N', 'desc'):
        v = getattr(gs, k, None)
        setattr(o, k, v.clone() if torch.is_tensor(v) else v)
    return o


def errs(o_x, o_F):
    r = {}
    for n, a, b in zip(('B', 'B_sub', 'B_ch'), o_x, o_F):
        if a is None or b is None or a.shape != b.shape:
            continue
        r[n] = CM.rel_l1(a, b)
    return r


def neg_and_linearity(gen, F, gs, s, c):
    """source semantics on the resident factors: superposition of two sources (s and a permuted copy), zero source, min output."""
    s2 = s[:, torch.randperm(s.shape[1], generator=torch.Generator().manual_seed(118)).to(s.device)]
    o1 = gen.outputs(F, gs, s, c); o2 = gen.outputs(F, gs, s2, c); o12 = gen.outputs(F, gs, s + s2, c)
    o0 = gen.outputs(F, gs, torch.zeros_like(s), c)
    sup = max(CM.rel_l1(a + b, ab) for a, b, ab in zip(o1, o2, o12) if a is not None)
    return {'superposition_rel_l1': sup, 'zero_source_max': max(float(x.abs().max()) for x in o0 if x is not None),
            'min_output': min(float(x.min()) for x in o1 if x is not None)}


def run(states, gen, tau, phi, meta, frames_fn=None):
    """states: iterator of (state_id, gs, s); evaluates A, F and the per-edit stale S on every state (no reset)."""
    A = ArmA(gen, tau, phi)
    genF = G.Gen117(gen.m, gen.kind)
    prevF = None
    res = dict(meta, tau=tau, phi=phi, events=[])
    digF, digA = {}, {}
    for i, (sid, gs, s) in enumerate(states):
        torch.cuda.synchronize()
        a0 = torch.cuda.Event(enable_timing=True); a1 = torch.cuda.Event(enable_timing=True)
        a0.record(); oA, info = A.step(gs, s); a1.record()
        f0 = torch.cuda.Event(enable_timing=True); f1 = torch.cuda.Event(enable_timing=True)
        f0.record(); fF = genF.factors(gs); oF = genF.outputs(fF, gs, s); f1.record()
        torch.cuda.synchronize()
        e = {'i': i, 'state': sid, **info, 'gen_ms_A_eager': a0.elapsed_time(a1), 'gen_ms_F_eager': f0.elapsed_time(f1),
             'err_A': errs(oA, oF)}
        if prevF is not None:                                     # per-edit stale (CAR: a_ch omitted -> B and B_sub only)
            oS = genF.outputs(prevF, gs, s)
            e['err_S'] = errs(oS, oF)
        if i % 8 == 0:
            e['source_semantics_A'] = neg_and_linearity(gen, A.F, gs, s, gen.cache)
        if frames_fn is not None:
            e['frame'] = frames_fn(i, oA[0], oF[0])
        dA = hashlib.sha256((oA[1] if oA[1] is not None else oA[0]).cpu().numpy().tobytes()).hexdigest()[:16]
        dF = hashlib.sha256((oF[1] if oF[1] is not None else oF[0]).cpu().numpy().tobytes()).hexdigest()[:16]
        e['revisit_F_equal'] = (digF[sid] == dF) if sid in digF else None
        e['revisit_A_equal_first_visit'] = (digA[sid] == dA) if sid in digA else None
        digF.setdefault(sid, dF); digA.setdefault(sid, dA)
        res['events'].append(e)
        prevF = {k: v for k, v in fF.items() if k != 'a_ch'}
        print('SIMA', meta.get('workload') or meta.get('sequence'), tau, i, sid, info['rows'], info['full_refresh'],
              {k: f'{v:.2e}' for k, v in e['err_A'].items()}, {k: f'{v:.2e}' for k, v in (e.get('err_S') or {}).items()}, flush=True)
    return res


def frames_s86(rt, cam):
    def fn(i, BA, BF):
        fa = torch.stack([x.torch().double() for x in rt.frame(R.t2d(BA.contiguous().view(-1)), cam, 512, 4, 7300 + i)])
        fb = torch.stack([x.torch().double() for x in rt.frame(R.t2d(BF.contiguous().view(-1)), cam, 512, 4, 7300 + i)])
        ta, tb = fa.view(3, 3, -1).sum(0), fb.view(3, 3, -1).sum(0)
        return {'image_rel_l1': float((ta - tb).abs().sum() / tb.sum()), 'pixel_rel_p99': float(torch.quantile((ta - tb).abs().sum(0) / tb.sum(0).clamp(min=1e-3 * float(tb.mean())), 0.99))}
    return fn


def main():
    G.assert_fp32_matmul()
    phi = float(opt.get('--phi', 1.0))
    if mode == 's86':
        wl, tau, out = pos[0], float(pos[1]), pos[2]
        scale = float(opt.get('--scale', 1.0))
        Q.refine(R.S, scale)
        case, start, ev = Q.workload(wl)
        model = R.load_model(case)
        rt = RS.RT117(start[0], case, model, start[1], graph=False, gen_opts={'compile': False})
        gen = G8.Gen118(model, 'coarse')
        cam = dict(R.C100.P['datasets'][case]['camera'], res=512)

        def states():
            rt.gs.hit = rt.hit.long().view(rt.N, R.K); rt.gs.dbin = rt.dbin.long().view(rt.N, R.K)
            yield start[2], rt.gs, rt.source()
            for g, L, sid in ev:
                rt.set_geom(g); rt.rebuild_state(); rt.set_light(L)
                rt.gs.hit = rt.hit.long().view(rt.N, R.K); rt.gs.dbin = rt.dbin.long().view(rt.N, R.K)
                yield sid, rt.gs, rt.source()
        meta = {'mode': 's86', 'workload': wl, 'scale': scale, 'N': int(rt.N), 'gpu': torch.cuda.get_device_name(),
                'checkpoint_sha256': hashlib.sha256(open(R.ROOT100 / case / 'model.pt', 'rb').read()).hexdigest()}
        res = run(states(), gen, tau, phi, meta, frames_s86(rt, cam) if opt.get('--frames', '0') == '1' else None)
    else:
        seqname, arm, tau, out = pos[0], pos[1], float(pos[2]), pos[3]
        import stageA118 as SA  # noqa: E402  (arm loader)
        model, kind = SA.load_arm(arm)
        gen = G8.Gen118(model, kind)
        seq = RP.C.sequences()[seqname]
        light = RP.PT.Lights(seq['light'])

        def states():
            for t, g in enumerate(seq['states']):
                rep = RP.Rep(g, model, kind, light, {})
                gs = rep.gs; gs.hit = gs.hit.long(); gs.dbin = gs.dbin.long()
                yield seq['label'][t], gs, rep.src
                del rep
        meta = {'mode': 'sss', 'sequence': seqname, 'arm': arm, 'kind': kind, 'gpu': torch.cuda.get_device_name()}
        res = run(states(), gen, tau, phi, meta)
    res['peak_mib'] = torch.cuda.max_memory_allocated() / 2 ** 20
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, 'w'), indent=1)
    print('DONE', out, flush=True)


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    os._exit(0)
