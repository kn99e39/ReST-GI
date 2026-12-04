"""WL118 scene86 end-to-end runtime arms (graph-captured, compiled head rows), timed exactly like WL117 run_b117.py.

  python rt118.py <workload> <F|E1|E2|A|S> OUT_STEM [--scale=s] [--tau=x] [--phi=x] [--memo=8] [--bucketcost=1] [--frames=1]

Arms (protocol wl118_bcd.json):
  F   WL117 RT117 with its one CUDA graph (geometry + relation + source -> table), unchanged.
  E1  same single-graph program with the geometry-invariant token inputs cached (Gen118.set_invariants).
  E2  E1 split into a factors graph and an apply graph + geometry-state memo (LRU, keyed by the workload geometry, verified by
      bitwise equality of the re-traced relation); a verified hit runs the apply graph on the stored factors.
  A   token graph (prepare + exact tokens + per-patch change vs t_ref) -> host decision (one sync) -> head refresh graph (all rows) or
      a bucketed row-subset head graph -> apply graph.
  S   diagnostic lower bound: apply graph on the first state's factors (current relation / source), no generator.
Every arm re-traces the full relation (common control). Untimed per event: table of a fresh eager gen117 full recompute of the same
state (rel L1 / max rel of the arm's table vs it), optional paired frames (512^2 x 4 spp, same seed).
"""
import collections, hashlib, json, math, os, statistics, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(EXP / 'ecro_rt117')); sys.path.insert(0, str(EXP / 'ecro_dyn101'))
os.environ['FREEZE'] = '1'
import seq101 as Q  # noqa: E402
import rt117_sss as RS  # noqa: E402
import gen117 as G  # noqa: E402
import gen118 as G8  # noqa: E402
import common118 as CM  # noqa: E402
R = RS.R
torch, mi, dr = R.torch, R.mi, R.dr

wl, arm, stem = sys.argv[1], sys.argv[2], sys.argv[3]
opt = {a.split('=')[0]: a.split('=')[1] for a in sys.argv[4:] if '=' in a}
scale = float(opt.get('--scale', 1.0)); tau = float(opt.get('--tau', 0.0)); phi = float(opt.get('--phi', 1.0))
memo_cap = int(opt.get('--memo', 8)); frames = opt.get('--frames', '0') == '1'
K = R.K


class Arms:
    def __init__(self, rt, model, arm):
        self.rt, self.arm = rt, arm
        self.gen = G8.Gen118(model, 'coarse', compile=True)
        self.genF = G.Gen117(model, 'coarse')                      # untimed reference (eager, uncompiled)
        gs = rt.gs
        self.gen.set_invariants(gs)
        self.area = gs.area.clone()                                   # rigid edits: patch areas are invariant (checked per event)
        N = self.N = rt.N
        dv = gs.cen.device
        m = model
        self.Fb = {'c': torch.zeros(N, self.gen.NB, 3, m.R, device=dv), 'a': torch.zeros(N, self.gen.NB, 3, m.R, device=dv),
                   'Q': torch.zeros(N, 3, m.RHO, m.R, device=dv), 'P': torch.zeros(N, 3, m.R, m.RHO, device=dv)}
        self.t_ref = torch.zeros(N, self.gen.d, device=dv)
        self.memo = collections.OrderedDict()
        self.stats = {'refresh': 0, 'partial': 0, 'none': 0, 'rows': [], 'memo_hits': 0, 'memo_misses': 0}
        self.capture_ms = {}
        self.prog = {}

    def geo(self):
        rt, gs = self.rt, self.rt.gs
        return {'cen': gs.cen, 'nrm': gs.nrm, 'tan': gs.tan, 'area': gs.area, 'mat': gs.mat,
                'hit': rt.hit.view(self.N, K), 'dbin': rt.dbin.view(self.N, K)}

    def _gs(self, cen, nrm, tan, area, mat, hit, dbin):
        g2 = R.M.GeoState.__new__(R.M.GeoState)
        g2.N, g2.cen, g2.nrm, g2.tan, g2.area, g2.mat, g2.hit, g2.dbin = self.N, cen, nrm, tan, area, mat, hit.long(), dbin.long()
        return g2

    # ------------------------------------------------------------------------------------------ programs
    def build(self, s):
        gen, Fb, N = self.gen, self.Fb, self.N
        t0 = time.perf_counter()
        geo = {k: v.clone() for k, v in self.geo().items()}

        def full_e1(cen, nrm, tan, area, mat, hit, dbin, s):
            g2 = self._gs(cen, nrm, tan, area, mat, hit, dbin)
            c = gen.prepare(g2)
            f = gen.factors(g2, c)
            return (gen.apply(f, g2, s, c)[0].contiguous(),)

        def factors(cen, nrm, tan, area, mat, hit, dbin):
            g2 = self._gs(cen, nrm, tan, area, mat, hit, dbin)
            c = gen.prepare(g2)
            t = gen.tokens(g2, c)
            f = CM.heads(gen, t, g2)
            for k in Fb:
                Fb[k].copy_(f[k])
            self.t_ref.copy_(t)
            return (t,)

        def tok(cen, nrm, tan, area, mat, hit, dbin):
            g2 = self._gs(cen, nrm, tan, area, mat, hit, dbin)
            c = gen.prepare(g2)
            t = gen.tokens(g2, c)
            return t, G8.Gen118.token_change(t, self.t_ref)

        def apply(hit, dbin, s):
            ok = hit >= 0
            g2 = type('S', (), {})(); g2.N = N; g2.area = self.area          # persistent copy (rt.gs is re-created per edit)
            c = {'gidx': (hit.long().clamp(min=0) * gen.NB + dbin.long()).reshape(-1), 'gw': (gen.m.rw.view(1, gen.K) * ok).reshape(-1, 1)}
            return (gen.apply(Fb, g2, s, c)[0].contiguous(),)
        if self.arm == 'E1':
            self.prog['full'] = G.GraphProgram(full_e1, dict(geo, s=s))
        else:
            self.prog['factors'] = G.GraphProgram(factors, geo)
            self.prog['apply'] = G.GraphProgram(apply, {'hit': geo['hit'], 'dbin': geo['dbin'], 's': s})
            if self.arm == 'A':
                self.prog['tok'] = G.GraphProgram(tok, geo)
                tb = self.prog['tok'].out[0]

                def heads_full():
                    cf, af = gen.heads_ca(tb)
                    Qf, Pf = gen.heads_QP(tb)
                    for k, v in (('c', cf), ('a', af), ('Q', Qf), ('P', Pf)):
                        Fb[k].copy_(v)
                    self.t_ref.copy_(tb)
                    return (self.t_ref,)
                self.prog['heads_full'] = G.GraphProgram(heads_full, {})
                self.bk = G8.buckets(N)
                for b in self.bk:
                    if b == N:
                        continue

                    def heads_b(idx):
                        rows = gen.heads_rows(tb, idx)
                        G8.Gen118.scatter_rows(Fb, rows, idx)
                        self.t_ref.index_copy_(0, idx, tb.index_select(0, idx))
                        return (self.t_ref,)
                    self.prog[f'heads_{b}'] = G.GraphProgram(heads_b, {'idx': torch.arange(b, device=s.device)})
        R.sync()
        self.capture_ms['all_programs'] = 1e3 * (time.perf_counter() - t0)
        # initial state: exact full factors for every non-E1 arm
        if self.arm != 'E1':
            self.prog['factors'](**self.geo())
        R.sync()

    # ------------------------------------------------------------------------------------------ per-event generator + apply
    @torch.no_grad()
    def respond(self, s, key):
        a = self.arm
        if a != 'S':                                                  # E1 cache validity (timed: part of the arm's dependency tracking)
            assert torch.equal(self.rt.gs.area, self.area) and torch.equal(self.rt.gs.mat, self.gen.inv['mat']), 'invariant inputs changed'
        if a == 'E1':
            return self.prog['full'](**self.geo(), s=s)[0]
        if a == 'S':
            return self.prog['apply'](hit=self.rt.hit.view(self.N, K), dbin=self.rt.dbin.view(self.N, K), s=s)[0]
        if a == 'E2':
            hit, dbin = self.rt.hit, self.rt.dbin
            e = self.memo.get(key)
            if e is not None and torch.equal(e['hit'], hit) and torch.equal(e['dbin'], dbin):
                for k in self.Fb:
                    self.Fb[k].copy_(e['F'][k])
                self.memo.move_to_end(key); self.stats['memo_hits'] += 1
            else:
                self.prog['factors'](**self.geo())
                self.memo[key] = {'hit': hit.clone(), 'dbin': dbin.clone(), 'F': {k: v.clone() for k, v in self.Fb.items()}}
                self.memo.move_to_end(key); self.stats['memo_misses'] += 1
                while len(self.memo) > memo_cap:
                    self.memo.popitem(last=False)
            return self.prog['apply'](hit=hit.view(self.N, K), dbin=dbin.view(self.N, K), s=s)[0]
        # A
        t, rel = self.prog['tok'](**self.geo())
        sel = rel > tau
        n = int(sel.sum())                                          # the one host sync of the decision
        if n > phi * self.N:
            self.prog['heads_full'](); self.stats['refresh'] += 1
        elif n > 0:
            idx = torch.nonzero(sel)[:, 0]
            b = next(x for x in self.bk if x >= n)
            if b == self.N:
                self.prog['heads_full'](); self.stats['refresh'] += 1
            else:
                self.prog[f'heads_{b}'](idx=G8.pad_idx(idx, b)); self.stats['partial'] += 1
        else:
            self.stats['none'] += 1
        self.stats['rows'].append(n)
        return self.prog['apply'](hit=self.rt.hit.view(self.N, K), dbin=self.rt.dbin.view(self.N, K), s=s)[0]

    def memory(self):
        mb = lambda d: sum(v.numel() * v.element_size() for v in d.values()) / 2 ** 20
        return {'factor_buffers_mib': mb(self.Fb), 't_ref_mib': self.t_ref.numel() * 4 / 2 ** 20, 'memo_states': len(self.memo),
                'memo_mib': sum(mb(e['F']) + (e['hit'].numel() + e['dbin'].numel()) * 4 / 2 ** 20 for e in self.memo.values()),
                'invariants_mib': sum(v.numel() * v.element_size() for v in self.gen.inv.values()) / 2 ** 20}


def timed(fn, reps):
    for _ in range(3):
        fn()
    R.sync()
    ms = []
    for _ in range(reps):
        R.sync(); t0 = time.perf_counter(); fn(); R.sync(); ms.append(1e3 * (time.perf_counter() - t0))
    return {'median_ms': statistics.median(ms), 'p90_ms': sorted(ms)[int(0.9 * (len(ms) - 1))]}


def main():
    G.assert_fp32_matmul()
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 64
    Q.refine(R.S, scale)
    case, start, ev = Q.workload(wl)
    Fres = [(f['res'], f['spp']) for f in [Q.P['frame']['primary']]]
    model = R.load_model(case)
    cam = dict(R.C100.P['datasets'][case]['camera'], res=512)
    t_init = time.perf_counter()
    rt = RS.RT117(start[0], case, model, start[1], graph=(arm == 'F'), gen_opts={'compile': True})
    R.sync()
    s0 = rt.source()
    rt.gs.hit = rt.hit.long().view(rt.N, K); rt.gs.dbin = rt.dbin.long().view(rt.N, K)
    ar = None if arm == 'F' else Arms(rt, model, arm)
    if ar is not None:
        ar.build(s0)
    else:
        rt.respond(s0)                                              # builds the WL117 graph
    R.sync(); t_init = 1e3 * (time.perf_counter() - t_init)
    res = {'workload': wl, 'arm': arm, 'scale': scale, 'tau': tau, 'phi': phi, 'memo_cap': memo_cap, 'N': int(rt.N), 'gpu': torch.cuda.get_device_name(),
           'versions': {'torch': torch.__version__, 'mitsuba': mi.__version__, 'drjit': dr.__version__}, 'init_ms_incl_capture': t_init,
           'capture_ms': None if ar is None else ar.capture_ms, 'snapshot_before': Q.gpu_snapshot(), 'events': []}
    if opt.get('--bucketcost') == '1' and arm == 'A':
        bc = {'full': timed(lambda: ar.prog['heads_full'](), 50)}
        for b in ar.bk[:-1]:
            idx = torch.randperm(ar.N, device=s0.device)[:b].sort().values
            bc[str(b)] = timed(lambda: ar.prog[f'heads_{b}'](idx=idx), 50)
        bc['tok'] = timed(lambda: ar.prog['tok'](**ar.geo()), 50)
        bc['apply'] = timed(lambda: ar.prog['apply'](hit=rt.hit.view(ar.N, K), dbin=rt.dbin.view(ar.N, K), s=s0), 50)
        res['bucket_cost'] = bc
        ar.prog['factors'](**ar.geo())                             # restore exact factors after the cost probe
    for i, (g, L, sid) in enumerate(ev):
        warm = i < Q.WARM
        tm = {}

        def T(name, fn):
            R.sync(); t0 = time.perf_counter(); r = fn(); R.sync(); tm[name] = 1e3 * (time.perf_counter() - t0); return r
        R.sync(); t0 = time.perf_counter()
        T('geometry_update', lambda: rt.set_geom(g))
        T('relation_update', lambda: rt.rebuild_state())
        T('lights', lambda: rt.set_light(L))
        s = T('source', lambda: rt.source())
        key = json.dumps(g, sort_keys=True)
        B = T('generator_apply', lambda: rt.respond(s)[0] if ar is None else ar.respond(s, key))
        Bd = T('table_handoff', lambda: R.t2d(B.contiguous().view(-1)))
        T('frame', lambda: rt.frame(Bd, cam, 512, 1, 9000 + i))
        R.sync(); total = 1e3 * (time.perf_counter() - t0)
        # ---- untimed: fresh eager gen117 full recompute of the same state
        Bt = B.detach().clone()
        rt.gs.hit = rt.hit.long().view(rt.N, K); rt.gs.dbin = rt.dbin.long().view(rt.N, K)
        genF = ar.genF if ar is not None else G.Gen117(model, 'coarse')
        fF = genF.factors(rt.gs); BF = genF.apply(fF, rt.gs, s)[0].contiguous()
        e = {'i': i, 'state': sid, 'warm': warm, 'total_ms': total, 'parts_ms': tm,
             'table_rel_l1_vs_F': CM.rel_l1(Bt, BF), 'table_max_rel_vs_F': float(((Bt.double() - BF.double()).abs() / BF.double().abs().clamp(min=1e-6 * float(BF.abs().max()))).max()),
             'table_min': float(Bt.min())}
        if ar is not None and arm == 'A':
            e['rows'] = ar.stats['rows'][-1]
        if frames and not warm:
            fa = torch.stack([x.torch().double() for x in rt.frame(R.t2d(Bt.view(-1)), cam, 512, 4, 7400 + i)])
            fb = torch.stack([x.torch().double() for x in rt.frame(R.t2d(BF.view(-1)), cam, 512, 4, 7400 + i)])
            ta, tb = fa.view(3, 3, -1).sum(0), fb.view(3, 3, -1).sum(0)
            e['frame_image_rel_l1_vs_F'] = float((ta - tb).abs().sum() / tb.sum())
        res['events'].append(e)
        if i % 8 == 0 or i == len(ev) - 1:
            print(wl, arm, i, sid, round(total, 2), {k: round(v, 2) for k, v in tm.items()}, f"{e['table_rel_l1_vs_F']:.1e}", e.get('rows'), flush=True)
    # ---- controls: camera-only (static frame, table reused) and source-only (apply on resident factors) on the final state
    Bd = R.t2d(B.contiguous().view(-1))
    res['camera_only_frame'] = timed(lambda: rt.frame(Bd, cam, 512, 1, 9600), 30)    # table reused; the frozen frame program is the cost
    if ar is not None and arm != 'E1':
        res['source_only'] = timed(lambda: (rt.set_light(ev[0][1]), ar.prog['apply'](hit=rt.hit.view(ar.N, K), dbin=rt.dbin.view(ar.N, K), s=rt.source())), 30)
    res['memory'] = {'torch_peak_mib': torch.cuda.max_memory_allocated() / 2 ** 20, **({} if ar is None else ar.memory())}
    res['arm_stats'] = None if ar is None else {k: (v if k != 'rows' else Q.stats(v)) for k, v in ar.stats.items()}
    res['snapshot_after'] = Q.gpu_snapshot()
    tim = [e for e in res['events'] if not e['warm']]
    res['summary'] = {'total_ms': Q.stats([e['total_ms'] for e in tim]),
                      'parts_ms': {k: Q.stats([e['parts_ms'][k] for e in tim]) for k in tim[0]['parts_ms']},
                      'dynamic_frame_ms': Q.stats([sum(e['parts_ms'].values()) for e in tim]),
                      'table_rel_l1_vs_F_max': max(e['table_rel_l1_vs_F'] for e in res['events']),
                      'table_min_min': min(e['table_min'] for e in res['events'])}
    Path(stem).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(stem + '.json', 'w'), indent=1)
    print('DONE', wl, arm, scale, tau, json.dumps({k: round(v, 3) for k, v in res['summary']['dynamic_frame_ms'].items() if k in ('median', 'p90')}),
          f"{res['summary']['table_rel_l1_vs_F_max']:.1e}", flush=True)


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    os._exit(0)
