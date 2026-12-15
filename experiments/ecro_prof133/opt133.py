"""WL133 optical workload: the WL130 frozen learned smooth response (C2_SMOOTH seed 13001) in the WL130A camera-visible frame on
B_SPH (smooth glass sphere, checker room, one white light), profiled without changing any statement (protocol prof133.json, W_O).

Legacy stack: external/8dna26/.venv-cu128. Imports ecro_cam130a (scene130a / camopt130a / walk130a / stage130a helpers) and
ecro_mch130 (eval130 / compose130 / response130) unchanged. New code: timing / memory around their calls; counting replicas of
compose130.compose_atoms and camopt130a.smooth_chain (statement-identical copies with counters, used only in 'detail', checked
against the unpatched functions); timing wrappers installed on module attributes in 'detail' only (parity checked).

One deployed candidate = arm B3_s13001 (camera excursion with the learned response, its own C2_s13001 receiver maps). The physical
response (B2 / B4 PhysK) is profiled as a separate comparator of the same machinery, never summed with the learned arm.

  python opt133.py MODE OUT_JSON [--quick]     MODE in base | detail | dynamic | cold | nsys
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common133 as C  # noqa: E402

CAMD = C.EXP / 'ecro_cam130a'
sys.path.insert(0, str(CAMD))
os.environ.pop('CAM130A_DEV', None)
import torch  # noqa: E402
import scene130a as SC  # noqa: E402
import walk130a as W  # noqa: E402
import camopt130a as CA  # noqa: E402
import stage130a as SA  # noqa: E402

CM, O, S, R, TD = SC.CM, SC.O, SC.S, SC.R, SC.TD
import response130 as RS  # noqa: E402
import eval130 as EV  # noqa: E402
import compose130 as K  # noqa: E402

DT, DEV = O.DT, O.DEV
ARM_MAP, ARM_CAM, SEED = 'C2_s13001', 'B3_s13001', 13001


def sync():
    try:
        W.dr.sync_thread()
    except Exception:  # noqa: BLE001
        pass
    torch.cuda.synchronize()


def scene(name):
    pr = SA.protocol()
    sc = SA.scenes(pr)[name]
    SC.activate(sc)
    return pr, sc


def nets_for(pr, sc):
    nets, hashes = SA.frozen_nets(pr, sc.pl.dom.alpha > 0)
    return nets, hashes


def maps_for(pr, sc, nets, arms=(ARM_MAP,), n_half=None, rec=None, mt=None):
    """stage130a.stage_maps (non-plain room path) for the given map arms only; same seeds. Returns {f'{kind}:{arm}': maps mean over halves}."""
    pm = pr['maps']
    n_half = n_half or pm['n_half']
    seed0 = SA.scene_seed(pr, sc.name) + pm['seed_offset']
    acc, info_all = {}, {}
    run = (lambda n, f: mt.run(n, f)) if mt is not None else (lambda n, f: f())
    for j in sc.emitting():
        lt = sc.lights[j]
        g = torch.Generator(device=DEV); g.manual_seed(seed0 + 17 * j)
        sync(); t0 = time.perf_counter()
        room = run(f'room_state_L{j}', lambda: SC.RoomStateTex(sc.pl, lt, pm['m_per_cell'], g))
        sync()
        if rec is not None:
            rec[f'room_state_L{j}_ms'] = 1e3 * (time.perf_counter() - t0)
        ctx = {'lt': lt, 'room': room, 'nets': nets}
        for kind, src in (('FIX', 'light'), ('BOUNCE', 'bounce')):
            sync(); t0 = time.perf_counter()
            res, info = run(f'maps_{kind}_L{j}', lambda: EV.run_config(sc.pl, src, lt, n_half, seed0 + 100 * j + (0 if kind == 'FIX' else 50),
                                                                        list(arms), ctx))
            sync()
            if rec is not None:
                rec[f'maps_{kind}_L{j}_ms'] = 1e3 * (time.perf_counter() - t0)
            for a in arms:
                k = f'{kind}:{a}'
                m = res[a]['maps'].mean(0)
                acc[k] = acc[k] + m if k in acc else m
                info_all[f'{k}:L{j}'] = {'seconds': info[a]['seconds'], 'ledger': info[a]['ledger'], 'n_atoms': info[a].get('n_atoms')}
            del res
    return acc, info_all


def irr(maps, a):
    return {'fix': CA.irradiance({'maps': maps[f'FIX:{a}'][None]}), 'bounce': CA.irradiance({'maps': maps[f'BOUNCE:{a}'][None]})}


def frame_parts(pr, sc, Es, arm_name, K_, cam='V0', res=None, spp_cam=32, spp_n=64, seed=1330000):
    res = res or pr['render']['res']
    ctx = TD.Ctx(sc.cfg(), cam, res)
    return ctx, res


# ------------------------------------------------------------------------------------------------ counting replicas (detail only)
COUNTS = {}


def compose_atoms_counted(pl, Kr, sink, Pb, f, d_in, flux, gen, ord_max=K.ORD_MAX, entry=True):
    """compose130.compose_atoms, statement-identical, plus per-order row / active / terminated / zero-weight counters."""
    dom = pl.dom
    led = K.Ledger()
    led.input = flux.sum(0)
    n0 = dom.normal(Pb, f)
    w_r, wt_r, w_t, wt_t, _ = Kr.interact(d_in, n0, False, gen)
    ex = flux * wt_r[:, None]
    sink.put(0, 0, Pb, w_r, ex, face=f)
    led.exit[0] += ex.sum(0)
    led.masked += (flux * (1 - wt_r - wt_t)[:, None]).sum(0)
    tau = flux * wt_t[:, None]
    Pc, D = Pb, w_t
    ntir = torch.zeros(Pb.shape[0], dtype=torch.long, device=K.DEV)
    act = tau.max(1).values > 0
    smooth = dom.alpha == 0
    cnt = COUNTS.setdefault('compose_atoms', {})
    row = cnt.setdefault('entry', {'rows': 0, 'calls': 0, 'response_evals': 0})
    row['rows'] += int(Pb.shape[0]); row['calls'] += 1; row['response_evals'] += int(Pb.shape[0])
    row['entry_transmitted_active'] = row.get('entry_transmitted_active', 0) + int(act.sum())
    k = 0
    for k in range(ord_max):
        c = cnt.setdefault(f'order{k + 1}', {'rows_processed': 0, 'active': 0, 'inactive_processed': 0, 'terminated_nonfinite': 0,
                                             'escaped_rows': 0, 'continued_active': 0, 'response_evals': 0, 'geometry_evals': 0})
        c['rows_processed'] += int(Pc.shape[0]); c['active'] += int(act.sum()); c['inactive_processed'] += int((~act).sum())
        c['response_evals'] += int(Pc.shape[0]); c['geometry_evals'] += int(Pc.shape[0])
        t, f2 = dom.leave(Pc, D)
        ok = act & torch.isfinite(t)
        c['terminated_nonfinite'] += int((act & ~ok).sum())
        led.lost += torch.where((act & ~ok)[:, None], tau, torch.zeros_like(tau)).sum(0)
        t = torch.where(ok, t, torch.zeros_like(t))
        att = torch.exp(-dom.sigma_a[None, :] * t[:, None])
        led.absorbed += torch.where(ok[:, None], tau * (1 - att), torch.zeros_like(tau)).sum(0)
        tau = torch.where(ok[:, None], tau * att, torch.zeros_like(tau))
        P2 = Pc + t[:, None] * D
        n2 = dom.normal(P2, f2)
        w_rf, wt_rf, w_tr, wt_tr, tir = Kr.interact(D, n2, True, gen)
        ex = torch.where(ok[:, None], tau * wt_tr[:, None], torch.zeros_like(tau))
        c['escaped_rows'] += int((ex.max(1).values > 0).sum())
        sink.put(K.A.fam_of_k(k), K.ord_group(k), P2, w_tr, ex, (ntir >= 1) if smooth else None, face=f2)
        led.exit[1 + k] += ex.sum(0)
        led.masked += torch.where(ok[:, None], tau * (1 - wt_rf - wt_tr)[:, None], torch.zeros_like(tau)).sum(0)
        ntir = ntir + (ok & tir).long()
        tau = torch.where(ok[:, None], tau * wt_rf[:, None], torch.zeros_like(tau))
        Pc, D, act = P2, w_rf, ok & (tau.max(1).values > 0)
        c['continued_active'] += int(act.sum())
        if not bool(act.any()):
            break
    led.trapped = tau.sum(0)
    led.orders = k + 1
    return led


class CallCounter:
    """Wraps a response object: counts interact() calls / rows and identical-input repeats of the previous call."""

    def __init__(self, Kr, tag):
        self.K, self.tag, self.last = Kr, tag, None
        self.c = COUNTS.setdefault(f'interact:{tag}', {'calls': 0, 'rows': 0, 'repeat_calls': 0, 'repeat_rows': 0})

    def interact(self, d, n, inside, gen):
        self.c['calls'] += 1; self.c['rows'] += int(d.shape[0])
        if self.last is not None and self.last[2] == inside and self.last[0].shape == d.shape and gen is None and \
                torch.equal(self.last[0], d) and torch.equal(self.last[1], n):
            self.c['repeat_calls'] += 1; self.c['repeat_rows'] += int(d.shape[0])
        self.last = (d.detach().clone(), n.detach().clone(), inside) if gen is None else None
        return self.K.interact(d, n, inside, gen)

    def __getattr__(self, k):
        return getattr(self.K, k)


def install_timers(T):
    """Synchronised wall timers on camopt130a module attributes (detail only)."""
    orig = {}

    def wrap(mod, name, key):
        f = getattr(mod, name)
        orig[(mod, name)] = f

        def g(*a, **k):
            sync(); t = time.perf_counter()
            out = f(*a, **k)
            sync(); T[key] = T.get(key, 0.0) + 1e3 * (time.perf_counter() - t)
            T[key + '_calls'] = T.get(key + '_calls', 0) + 1
            return out
        setattr(mod, name, g)
    wrap(SC, 'first_hit_ml', 'first_hit_ml')
    wrap(CA, 'smooth_chain', 'smooth_chain')
    wrap(CA, 'continuation', 'continuation')
    wrap(CA, 'room_opt', 'continuation/room_opt')
    wrap(W, 'walk_pt86', 'continuation/native_walk_pt86')
    return orig


def remove_timers(orig):
    for (mod, name), f in orig.items():
        setattr(mod, name, f)


# ------------------------------------------------------------------------------------------------ modes
def load_T0(quick):
    pr, sc = scene('B_SPH')
    nets, hashes = nets_for(pr, sc)
    maps_hist = torch.load(C.REPO / 'results' / 'cam130a' / 'scenes' / 'B_SPH' / 'maps.pt')
    maps = {k: maps_hist[k]['maps'] for k in maps_hist}
    return pr, sc, nets, hashes, maps


def camera_side(sc, ctx, cam, res, spp, seed, K_, arm, Es):
    return CA.camera_half(sc, ctx, cam, res, spp, seed, {arm: K_}, {arm: Es}, smooth_group=True)


def mode_base(a, out):
    P = C.protocol()['measurement']
    po = C.protocol()['workloads']['W_O']
    n = P['optical_reps_quick'] if a.quick else P['optical_reps']
    pr, sc, nets, hashes, maps = load_T0(a.quick)
    res = {'checkpoints': hashes, 'n': n}
    res['gate_before'] = C.gate()
    dom = sc.pl.dom
    KL, KP = RS.LearnK(dom, nets[SEED]), RS.PhysK(dom)
    El, Ep = irr(maps, ARM_MAP), irr(maps, 'B0')
    rr, cam, spp = po['res'], po['view'], po['spp_cam']
    ctx = TD.Ctx(sc.cfg(), cam, rr)
    seeds = iter(range(1330000, 1340000))
    res['camera_side_learned_ms'], _, _ = C.time_block(lambda: camera_side(sc, ctx, cam, rr, spp, next(seeds), KL, ARM_CAM, El), sync, 1, n)
    res['camera_side_physical_ms'], _, _ = C.time_block(lambda: camera_side(sc, ctx, cam, rr, spp, next(seeds), KP, 'B2', Ep), sync, 1, n)
    res['native_split_ms'], _, _ = C.time_block(lambda: W.render_n_split(ctx, po['spp_n'], next(seeds), chunk=R.chunk_for(rr, R.N_CHUNK)), sync, 1, n)
    res['opt_room_first_ms'], _, _ = C.time_block(lambda: CA.opt_readout_ml(sc.pl, cam, rr, {ARM_MAP: El}, po['opt_spp1'], po['opt_spp2'], next(seeds)), sync, 1, n)
    res['irradiance_from_maps_ms'], _, _ = C.time_block(lambda: irr(maps, ARM_MAP), sync, 2, n)
    nm = P['maps_reps_quick'] if a.quick else P['maps_reps']
    nh = po['maps_n_half_quick'] if a.quick else None
    rows = []
    for i in range(nm + 1):
        rec = {}
        sync(); t0 = time.perf_counter()
        maps_for(pr, sc, nets, (ARM_MAP,), n_half=nh, rec=rec)
        sync(); rec['total_ms'] = 1e3 * (time.perf_counter() - t0)
        rows.append(rec)
    res['maps_learned_first_ms'] = rows[0]
    res['maps_learned_ms'] = {k: C.stats([r[k] for r in rows[1:]]) for k in rows[0]}
    rows = []
    for i in range(nm + 1):
        rec = {}
        sync(); t0 = time.perf_counter()
        maps_for(pr, sc, nets, ('B4',), n_half=nh, rec=rec)
        sync(); rec['total_ms'] = 1e3 * (time.perf_counter() - t0)
        rows.append(rec)
    res['maps_physical_B4_ms'] = {k: C.stats([r[k] for r in rows[1:]]) for k in rows[0]}
    res['config'] = {'res': rr, 'view': cam, 'spp_cam': spp, 'spp_n': po['spp_n'], 'opt_spp': [po['opt_spp1'], po['opt_spp2']],
                     'maps_n_half': nh or pr['maps']['n_half']}
    res['gate_after'] = C.gate(timeout_s=1)
    res['env'] = C.env_record()
    C.jdump(res, out)


def mode_detail(a, out):
    po = C.protocol()['workloads']['W_O']
    pr, sc, nets, hashes, maps = load_T0(a.quick)
    dom = sc.pl.dom
    res = {'checkpoints': hashes}
    # ---- maps: historical parity of the learned arm (same seeds, arms subset) + counted composition
    nh = po['maps_n_half_quick'] if a.quick else None
    mt = C.MemTrack(sync)
    rec = {}
    m_plain, info_plain = maps_for(pr, sc, nets, (ARM_MAP,), n_half=nh, rec=rec, mt=mt)
    res['maps_plain_one_shot_ms'] = rec
    res['maps_memory'] = mt.rows
    res['maps_ledger'] = info_plain
    if nh is None:
        res['maps_parity_vs_WL130A'] = {k: float((m_plain[k].double() - maps[k].double()).abs().max() / maps[k].double().abs().max())
                                       for k in m_plain}
    COUNTS.clear()
    orig = K.compose_atoms
    K.compose_atoms = compose_atoms_counted
    EV.K.compose_atoms = compose_atoms_counted
    try:
        m_cnt, _ = maps_for(pr, sc, nets, (ARM_MAP,), n_half=nh)
    finally:
        K.compose_atoms = orig; EV.K.compose_atoms = orig
    res['maps_counted_parity_vs_plain'] = {k: float((m_cnt[k] - m_plain[k]).abs().max()) for k in m_plain}
    res['maps_counts'] = json.loads(json.dumps(COUNTS))
    res['maps_state_bytes'] = {'maps_per_kind_mean': {k: C.nbytes(v) for k, v in m_plain.items()}}
    mm, om, xb = K.new_sink(sc.pl, sc.lights[0])
    res['sink_bytes_two_halves'] = {'maps': C.nbytes(mm), 'omaps': C.nbytes(om), 'xb': C.nbytes(xb)}
    res['atom_batch_rows'] = 1 << 18
    del mm, om, xb
    # ---- camera side: counted / timed (one view, configured spp)
    El = irr(maps, ARM_MAP)
    rr, cam, spp = po['res'], po['view'], po['spp_cam']
    ctx = TD.Ctx(sc.cfg(), cam, rr)
    KL = RS.LearnK(dom, nets[SEED])
    plain = camera_side(sc, ctx, cam, rr, spp, 1331000, KL, ARM_CAM, El)
    T = {}
    orig_t = install_timers(T)
    COUNTS.clear()
    KC = CallCounter(KL, 'learned_camera')
    try:
        sync(); t0 = time.perf_counter()
        inst = camera_side(sc, ctx, cam, rr, spp, 1331000, KC, ARM_CAM, El)
        sync(); T['camera_half_total'] = 1e3 * (time.perf_counter() - t0)
    finally:
        remove_timers(orig_t)
    res['camera_timers_ms'] = T
    res['camera_counts'] = json.loads(json.dumps(COUNTS))
    res['camera_diag'] = {k: inst[k] for k in ('truncated', 'invocations', 'diag')}
    res['camera_parity_instrumented_vs_plain_maxabs'] = float(np.abs(inst['cam'][ARM_CAM] - plain['cam'][ARM_CAM]).max())
    res['camera_value_maxabs'] = float(np.abs(plain['cam'][ARM_CAM]).max())
    # run-to-run floor of the plain camera side (same seed; float atomics in Dr.Jit / torch reductions)
    plain2 = camera_side(sc, ctx, cam, rr, spp, 1331000, KL, ARM_CAM, El)
    res['camera_plain_run_to_run_maxabs'] = float(np.abs(plain2['cam'][ARM_CAM] - plain['cam'][ARM_CAM]).max())
    del plain2
    res['camera_parity_ok'] = res['camera_parity_instrumented_vs_plain_maxabs'] <= max(res['camera_plain_run_to_run_maxabs'],
                                                                                         1e-6 * res['camera_value_maxabs'])
    res['camera_samples'] = {'pixels': rr * rr, 'spp': spp, 'cover_fraction_domain': float(plain['cover'][..., 1].mean()),
                             'cover_fraction_room': float(plain['cover'][..., 2].mean()), 'cover_fraction_emitter': float(plain['cover'][..., 3].mean())}
    # ---- response network evaluation alone (rows of one camera chunk)
    nparam = sum(p.numel() for p in nets[SEED].parameters())
    res['response_net'] = {'parameters': int(nparam), 'architecture': str(nets[SEED])[:600]}
    g = torch.Generator(device=DEV); g.manual_seed(5)
    for nrows in (1 << 16, 1 << 20):
        d = torch.nn.functional.normalize(torch.randn((nrows, 3), generator=g, device=DEV, dtype=DT), dim=1)
        nn_ = torch.zeros_like(d); nn_[:, 2] = 1.0
        d[:, 2] = -d[:, 2].abs()
        st, _, _ = C.time_block(lambda: KL.interact(d, nn_, False, None), sync, 2, 10)
        sp, _, _ = C.time_block(lambda: RS.PhysK(dom).interact(d, nn_, False, None), sync, 2, 10)
        res[f'response_eval_rows{nrows}_ms'] = {'learned': st, 'physical': sp}
    res['torch_profiler_camera_side'] = C.torch_prof(lambda: camera_side(sc, ctx, cam, rr, 4, 1332000, KL, ARM_CAM, El), sync)
    res['peak_memory'] = C.mem()
    res['env'] = C.env_record()
    C.jdump(res, out)


def mode_dynamic(a, out):
    P = C.protocol()['measurement']
    po = C.protocol()['workloads']['W_O']
    n = 3 if a.quick else P['optical_dynamic_reps']
    nh = po['maps_n_half_quick'] if a.quick else None
    pr, sc0, nets, hashes, maps0 = load_T0(a.quick)
    rr, cam, spp = po['res'], po['view'], po['spp_cam']
    res = {'checkpoints': hashes}

    def frame(sc, maps, view, seed):
        """One deployed frame of the learned candidate at the profiling sample counts: native split + room-first OPT + camera side."""
        El = irr(maps, ARM_MAP)
        ctx = TD.Ctx(sc.cfg(), view, rr)
        r = {}
        sync(); t = time.perf_counter(); W.render_n_split(ctx, po['spp_n'], seed, chunk=R.chunk_for(rr, R.N_CHUNK)); sync()
        r['native_split_ms'] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter(); CA.opt_readout_ml(sc.pl, view, rr, {ARM_MAP: El}, po['opt_spp1'], po['opt_spp2'], seed + 1); sync()
        r['opt_room_first_ms'] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter(); camera_side(sc, ctx, view, rr, spp, seed + 2, RS.LearnK(sc.pl.dom, nets[SEED]), ARM_CAM, El); sync()
        r['camera_side_ms'] = 1e3 * (time.perf_counter() - t)
        return r
    # B: camera-only (cached maps; views V0 / V1 alternating)
    rows = []
    for i in range(n + 1):
        sync(); t0 = time.perf_counter()
        r = frame(sc0, maps0, ('V0', 'V1')[i % 2], 1350000 + 10 * i)
        r['total_ms'] = 1e3 * (time.perf_counter() - t0)
        rows.append(r)
    res['camera_only'] = {k: C.stats([r[k] for r in rows[1:]]) for k in rows[0]}
    # C: illumination colour change (E1_COL) and D/E: rigid move of the optical object (E2_MOV): maps recomputed + frame
    for name in ('E1_COL', 'E2_MOV'):
        rows = []
        for i in range(max(2, n // 2)):
            pr_, sc = scene(name)
            rec = {}
            sync(); t0 = time.perf_counter()
            mp, _ = maps_for(pr_, sc, nets, (ARM_MAP,), n_half=nh, rec=rec)
            sync(); rec['maps_total_ms'] = 1e3 * (time.perf_counter() - t0)
            rec.update(frame(sc, mp, cam, 1360000 + 10 * i))
            rec['total_ms'] = 1e3 * (time.perf_counter() - t0)
            rows.append(rec)
            del mp
            torch.cuda.empty_cache()
        res[name] = {k: C.stats([r[k] for r in rows]) for k in rows[0]}
    SC.activate(sc0)
    res['note'] = ('E1_COL changes only the light RGB; in this implementation every map is recomputed. E2_MOV moves the sphere (WL128 '
                   'translation); the room state, maps and camera side are recomputed; learned weights are reused unchanged.')
    res['env'] = C.env_record()
    C.jdump(res, out)


def mode_cold(a, out):
    t_start = float(os.environ.get('PROF133_T_START', '0'))
    po = C.protocol()['workloads']['W_O']
    t0 = time.perf_counter()
    res = {'process_start_to_main_s': (time.time() - t_start) if t_start else None}
    pr, sc, nets, hashes, maps = load_T0(True)
    sync(); res['load_scene_nets_maps_s'] = time.perf_counter() - t0
    El = irr(maps, ARM_MAP)
    rr, cam = po['res'], po['view']
    t = time.perf_counter(); ctx = TD.Ctx(sc.cfg(), cam, rr); sync(); res['drjit_ctx_s'] = time.perf_counter() - t
    KL = RS.LearnK(sc.pl.dom, nets[SEED])
    for k in ('first', 'second'):
        t = time.perf_counter(); camera_side(sc, ctx, cam, rr, 4, 1370000, KL, ARM_CAM, El); sync(); res[f'{k}_camera_side_4spp_ms'] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter(); W.render_n_split(ctx, 4, 1370001, chunk=R.chunk_for(rr, R.N_CHUNK)); sync(); res[f'{k}_native_split_4spp_ms'] = 1e3 * (time.perf_counter() - t)
    res['total_to_first_frame_s'] = time.perf_counter() - t0
    res['peak_memory'] = C.mem()
    res['env'] = C.env_record()
    C.jdump(res, out)


def mode_nsys(a, out):
    po = C.protocol()['workloads']['W_O']
    pr, sc, nets, hashes, maps = load_T0(True)
    El = irr(maps, ARM_MAP)
    rr, cam = po['res'], po['view']
    ctx = TD.Ctx(sc.cfg(), cam, rr)
    KL = RS.LearnK(sc.pl.dom, nets[SEED])
    camera_side(sc, ctx, cam, rr, 4, 1, KL, ARM_CAM, El); sync()
    for it in range(3):
        with C.nvtx(f'iter{it}/camera_side_8spp'):
            camera_side(sc, ctx, cam, rr, 8, 100 + it, KL, ARM_CAM, El); sync()
        with C.nvtx(f'iter{it}/native_split_8spp'):
            W.render_n_split(ctx, 8, 200 + it, chunk=R.chunk_for(rr, R.N_CHUNK)); sync()
    with C.nvtx('maps_FIX_small'):
        maps_for(pr, sc, nets, (ARM_MAP,), n_half=po['maps_n_half_quick']); sync()
    C.jdump({'done': True, 'env': C.env_record()}, out)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('mode'); ap.add_argument('out')
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    {'base': mode_base, 'detail': mode_detail, 'dynamic': mode_dynamic, 'cold': mode_cold, 'nsys': mode_nsys}[a.mode](a, Path(a.out))
    print('DONE', a.mode, a.out, flush=True)


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    C.flush_profiler()      # os._exit skips the CUPTI buffer flush at exit (Nsight Systems would lose the last kernels)
    os._exit(0)
