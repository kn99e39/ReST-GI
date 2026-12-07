"""WL119B (D01B) Stage C jobs: source information sufficiency and excursion-mechanism attribution (one job per call; atomic outputs;
an existing output skips the job). ROOT/wl119a links the WL119A run root (read-only).

  python stageC_b.py ROOT chains OBJ LEVEL SAMPLES SEED   excursion samples of the isolated object          C/chain_<OBJ>_L<LEVEL>_s<SEED>.npz
  python stageC_b.py ROOT gfine LAYOUT LEVEL K             dense glass state rays at an input encoding (group-0 scene)  C/gfine_*.npz
  python stageC_b.py ROOT colverify OBJ IDX SIDE REP        in-room verification of a collision side (s and F1 probes) C/colv_*.npz
  python stageC_b.py ROOT linpair REP                      C.10 physical superposition (A / B / AB, own seeds each)  C/linpair_sph.npz
  python stageC_b.py ROOT rough SEED                       rough-run nonlocality from the rough chain set             C/rough.json
OBJ: sph (smooth IOR 1.5 sphere at the WL119A fixture position), sphR (rough GGX 0.1 sphere, same position), lens (the LZ lens).
Superseded jobs (SUPERSEDED; main() refuses them with an error naming the replacement and writes nothing): 'srcan' (now srcan_b.py)
and 'collide' (now infofloor_b.py collide) were removed: their legacy versions wrote the live output names (C/srcan_*, C/dict_*,
C/op_*, C/collide_*) in formats the current analysis does not read, and every job skips an existing output, so one stale call would
have poisoned later stages; 'f2' (listed in an earlier version of this docstring, never dispatched here) is f2_b.py.
"""
import json, math, os, sys, time, zlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa: E402
import common_b as CB  # noqa: E402
import lens_b as LB  # noqa: E402

OBJS = {'sph': C.sphere_cfg('diel', C.FIX_SPHERE_C), 'sphR': C.sphere_cfg('rough', C.FIX_SPHERE_C), 'lens': CB.FIX['LZ']['object']}
DICT_N = 2048
DICT_SEED = {'sph': 1190601, 'lens': 1190602}
C2L_SEED_LENS = 1190603


def savez(fn, **kw):
    fn = Path(fn); fn.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(fn) + '.tmp.npz'); np.savez(tmp, **kw); os.replace(tmp, fn)


def jdump(x, fn):
    fn = Path(fn); fn.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(fn) + '.tmp'); tmp.write_text(json.dumps(x, indent=1)); os.replace(tmp, fn)


def c2_lights(obj):
    """The 160 Stage C2 lights of the object: the WL119A set for the sphere (c2_lights), a set sampled with the same rule around the lens."""
    if obj == 'lens':
        return C.sample_lights(np.random.default_rng(C2L_SEED_LENS), 160, LB.LENS_C, L=60.0)
    return C.c2_lights(160)


def dict_lights(obj):
    return C.sample_lights(np.random.default_rng(DICT_SEED['lens' if obj == 'lens' else 'sph']), DICT_N,
                           LB.LENS_C if obj == 'lens' else C.FIX_SPHERE_C, L=60.0)


def lens_root(root):
    return str(Path(root) / 'C')


# ------------------------------------------------------------------------------------------------ jobs
def job_chains(root, obj, level, samples, seed):
    import tracer_b as TB
    fn = root / 'C' / f'chain_{obj}_L{level}_s{seed}.npz'
    if fn.exists():
        return {}
    t0 = time.perf_counter()
    cs = TB.chain_set(OBJS[obj], level, samples, seed, root=lens_root(root))
    savez(fn, **{k: v for k, v in cs.items() if isinstance(v, np.ndarray)}, ncell=cs['ncell'], level=cs['level'], samples=cs['samples'])
    return {'n': int(len(cs['tau'])), 's': round(time.perf_counter() - t0, 1)}


def job_gfine(root, lay, lev, k):
    """Dense glass state rays of the input encoding (lev, k) on the WL119A C2 group-0 scene (the state every WL119A / WL119B fit uses):
    kappa_f = 8 rays per input cell (uniform point in the object cell at `lev`, uniform direction in the sub-bin of that cell's frame),
    valid on the outer side of the true normal; a ray that hits a front-facing room patch (not an emitter, not the object) contributes
    row = input cell, col = hit * 64 + dbin, value = max(w . n_true, 0) * dOmega_subbin / kappa_f  (E1_f = G_f @ Bq, an irradiance in
    the same true-cosine measure as s and W_true)."""
    import tracer_b as TB
    import src_b as SB
    mi, dr = TB.mi, TB.dr
    nm = SB.LEVEL_NAMES[lev]
    fn = root / 'C' / f'gfine_{lay}_{nm}_m{k * k}.npz'
    if fn.exists():
        return {}
    z = np.load(root / 'wl119a' / ('C2_S' if lay == 'coarse' else 'C2s_S') / 'lt_0000_r0.npz')
    cfg = json.loads(str(z['cfg']))
    ctx = TB.Ctx(cfg, None, 32, root=lens_root(root))
    nc = C.SPH_NPHI * C.SPH_NZ * lev * lev; m = k * k; nin = nc * C.NB * m; kap = 8
    n = nin * kap
    rng = TB.Rng(1190740 + lev * 10 + k, n)
    lane = dr.arange(TB.U, n); slot = lane // kap
    cell = slot // (C.NB * m); rem = slot % (C.NB * m); bn = rem // m; sb = rem % m
    u2 = rng.next_2d()
    p, nn, fr = ctx._cell_point(cell, lev, u2.x, u2.y)
    zb = TB.F(bn // C.NPHI) * k + TB.F(sb // k); pb = TB.F(bn % C.NPHI) * k + TB.F(sb % k)
    zz = (zb + rng.next_1d()) / (C.NZ * k); ph = (pb + rng.next_1d()) * (2 * math.pi / (C.NPHI * k)) - math.pi
    r = dr.safe_sqrt(1.0 - zz * zz)
    t, bv, nf = fr
    w = t * (r * dr.cos(ph)) + bv * (r * dr.sin(ph)) + nf * zz
    cs = dr.dot(w, nn)
    ok = cs > 1e-3
    si = ctx.scene.ray_intersect(mi.Ray3f(p + nn * 1e-4, w), ok)
    valid = ok & si.is_valid() & dr.eq(si.emitter(ctx.scene, ok), None) & (dr.dot(si.n, -w) > 1e-6)
    ph_, bh, _ = ctx.locate(si, -w)
    valid &= (ph_ >= 0) & (ph_ < ctx.L.NRECT)
    dr.eval(valid, ph_, bh, cs); dr.sync_thread()
    v = np.asarray(valid, bool)
    rows = np.asarray(slot)[v].astype(np.int32); cols = (np.asarray(ph_)[v].astype(np.int64) * C.NB + np.asarray(bh)[v]).astype(np.int32)
    vals = (np.asarray(cs)[v] * (2 * math.pi / (C.NB * m)) / kap).astype(np.float32)
    N = ctx.L.N
    savez(fn, rows=rows, cols=cols, vals=vals, shape=np.array([nin, N * C.NB]), level=lev, k=k)
    return {'n_rays': int(n), 'valid': int(v.sum())}


def single_light_measure(root, obj, light, nrep, seed0):
    """In-room single-light measurements at the object's coarse output cells (light alone in its own scene):
      F1 [nrep, ncell, NB]  first-event (probe event 1) outgoing radiance by the renderer's table probes (tracer_d01 build_table,
                            in-room scene, glass_samples per slot) -- independent of the chain-set / analytic machinery of Stage C;
      s  [nrep, ncell, NB]  converged direct irradiance per (cell, bin) (src_b cone sampling, an independent point set per replica;
                            in-room equal to the isolated value: the lights lie above the object with no room surface in between).
    Channel 0 (white lights)."""
    import tracer_b as TB
    import torch
    import src_b as SB
    o = OBJS[obj] if obj != 'lens' else CB.FIX['LZ']['object']
    cfg = {'object': dict(o), 'lights': [light]}
    ctx = TB.Ctx(cfg, None, 32, root=lens_root(root))
    nr = ctx.L.NRECT
    G = SB.ObjGeo(o, torch.device('cuda'))
    F1, S = [], []
    for rep in range(nrep):
        tab = ctx.build_table(16, seed0 + rep, sub=1, glass_samples=1024)
        F1.append(np.asarray(tab['F1'])[nr:, :, 0].astype(np.float32))
        g = torch.Generator(device='cuda').manual_seed(int(seed0 + 500 + rep))
        S.append(G.irradiance(1, 1, [light], 2048, 64, g)[0].cpu().numpy().astype(np.float32))
    return np.stack(F1), np.stack(S)


def job_colverify(root, obj, idx, side, nrep):
    """One side of a collision (infofloor_b collide result `idx`): every light of the side measured alone in its own scene (no mutual
    sphere occlusion); the side's fields are the weighted superposition, formed in the analysis (linearity of transport in the source).
    The seeds depend on (obj, light, replica) only: a light on both sides is measured with the same replicas on both sides (common
    random numbers); analyzeC_b.collisions takes its SEs from replica-paired side differences."""
    fn = root / 'C' / f'colv_{obj}_{idx}_{side}.npz'
    res = json.loads((root / 'C' / f'collide_{obj}.json').read_text())
    w = res['results'][idx][side]
    if fn.exists():                    # resume: the existing measurement must belong to this result's side (else a stale file: refuse)
        import infofloor_b as IF
        z = np.load(fn)
        bad = IF.colv_mismatch(z['ids'] if 'ids' in z.files else None, z['w'] if 'w' in z.files else None, w)
        if bad:
            raise ValueError(f'C/{fn.name} does not belong to collide result {idx} side {side}: {bad}; delete C/colv_{obj}_* and re-run')
        return {}
    lights = dict_lights(obj)
    ids = sorted(int(j) for j in w)
    F1, S = [], []
    for j in ids:
        f, s_ = single_light_measure(root, obj, lights[j], nrep, 1191470000 + (zlib.crc32(f'{obj}|{j}'.encode()) % 9973) * 10)
        F1.append(f); S.append(s_)
    savez(fn, F1=np.stack(F1), s=np.stack(S), ids=np.array(ids), w=np.array([w[str(j)] if str(j) in w else w[j] for j in ids]), nrep=nrep)
    return {'n_lights': len(ids)}


def non_occluding_pair(obj):
    """A deterministic pair of C2 training lights whose spheres (radius + 0.02 m) cross neither the segments from the object's upper
    surface points to the other light nor those to the room points around the object (floor ring 0.3-0.8 m): checked analytically."""
    lights = c2_lights(obj)[:128]
    oc = np.asarray(LB.LENS_C if obj == 'lens' else C.FIX_SPHERE_C, float)
    rr = LB.R_AP if obj == 'lens' else C.R_SPH
    rng = np.random.default_rng(5)
    v = rng.normal(size=(400, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True); v[:, 1] = np.abs(v[:, 1])
    pts = oc + rr * v
    ang = rng.uniform(0, 2 * np.pi, 400); rad = rng.uniform(0.3, 0.8, 400)
    pts = np.concatenate([pts, np.stack([oc[0] + rad * np.cos(ang), np.zeros(400), oc[2] + rad * np.sin(ang)], 1)])

    def crosses(src_pts, target, occ):
        d = target[None] - src_pts; L = np.linalg.norm(d, axis=1); d = d / L[:, None]
        oc_ = src_pts - occ; b = (oc_ * d).sum(1); c = (oc_ * oc_).sum(1) - (C.R_LIGHT + 0.02) ** 2; disc = b * b - c
        t = -b - np.sqrt(np.maximum(disc, 0))
        return np.any((disc >= 0) & (t > 0) & (t < L))
    for i in range(len(lights)):
        for j in range(i + 1, len(lights)):
            A = np.asarray(lights[i]['pos'], float); Bp = np.asarray(lights[j]['pos'], float)
            if np.linalg.norm(A - Bp) < 0.5:
                continue
            if not crosses(pts, A, Bp) and not crosses(pts, Bp, A):
                return i, j
    raise RuntimeError('no non-occluding pair')


LINPAIR_SEED_IDX = {'A': 1, 'B': 2, 'AB': 3}       # distinct streams per configuration: A, B and AB independent (analyzeC_b.linearity)


def job_linpair(root, nrep):
    """C.10 physical superposition: F1 with lights A and B together (both spheres present) vs A alone + B alone (sphere; in-room probes).
    Every configuration has its own seed per replica (A and B independent, as the debiased superposition statistic assumes)."""
    import tracer_b as TB
    fn = root / 'C' / 'linpair_sph.npz'
    if fn.exists():
        return {}
    i, j = non_occluding_pair('sph')
    L = c2_lights('sph')
    out = {}
    for name, ls in (('A', [L[i]]), ('B', [L[j]]), ('AB', [L[i], L[j]])):
        cfg = {'object': dict(OBJS['sph']), 'lights': ls}
        ctx = TB.Ctx(cfg, None, 32, root=lens_root(root))
        nr = ctx.L.NRECT
        sd = 1191480000 + LINPAIR_SEED_IDX[name]
        out[name] = np.stack([np.asarray(ctx.build_table(16, sd + 10 * rep, sub=1, glass_samples=1024)['F1'])[nr:, :, 0]
                              for rep in range(nrep)]).astype(np.float32)
    savez(fn, A=out['A'], B=out['B'], AB=out['AB'], pair=np.array([i, j]))
    return {'pair': [i, j]}


def job_rough(root, seed_a):
    """Rough-run nonlocality (alpha 0.1 sphere, ECRO layout outputs): exit-patch != output-patch share of the outgoing throughput,
    geodesic exit displacement and the number of interactions per run."""
    import torch
    import src_b as SB
    dev = torch.device('cuda')
    fn = root / 'C' / 'rough.json'
    if fn.exists():
        return {}
    G = SB.ObjGeo(OBJS['sphR'], dev)
    z = np.load(root / 'C' / f'chain_sphR_L1_s{seed_a}.npz')
    zs = np.load(root / 'C' / f'chain_sph_L1_s{seed_a}.npz')
    out = {}
    for name, zz, g in (('rough', z, G), ('smooth', zs, SB.ObjGeo(OBJS['sph'], dev))):
        xe = torch.as_tensor(zz['xe'], dtype=torch.float64, device=dev); tau = torch.as_tensor(zz['tau'], dtype=torch.float64, device=dev)
        cell = torch.as_tensor(zz['cell'].astype(np.int64), device=dev)
        op = cell // C.NB
        ip = g.cell_of(xe, 1)
        # geodesic angle between the output cell centre normal and the exit point normal
        fr = g.frames(1)
        nc = fr[op, 2]; ne = g.normal(xe)
        ang = torch.arccos(torch.clamp((nc * ne).sum(1), -1, 1))
        w = tau / tau.sum()
        out[name] = {'nonlocal_throughput_share': float((w * (ip != op)).sum()), 'geodesic_deg_median': float(torch.quantile(torch.rad2deg(ang), 0.5)),
                     'geodesic_deg_q90': float(torch.quantile(torch.rad2deg(ang), 0.9)),
                     'interactions_mean': float(np.mean(zz['nint'])), 'interactions_q99': float(np.quantile(zz['nint'], 0.99)),
                     'still_inside_frac': float(((zz['flags'] >> 3) & 1).mean())}
    jdump(out, fn)
    return {}


SUPERSEDED = {'srcan': 'srcan_b.py (python srcan_b.py ROOT OBJ OUTLEV [SCALE])',
              'collide': 'infofloor_b.py (python infofloor_b.py ROOT OBJ collide)',
              'f2': 'f2_b.py (python f2_b.py ROOT [SCALE])'}


def main():
    root = Path(sys.argv[1]); job = sys.argv[2]; a = sys.argv[3:]
    if job in SUPERSEDED:
        raise SystemExit(f"stageC_b.py: job '{job}' is superseded by {SUPERSEDED[job]} and was removed (its legacy outputs used the live "
                         "file names in formats the current Stage C analysis does not read); nothing was run or written")
    t0 = time.perf_counter()
    if job == 'chains':
        info = job_chains(root, a[0], int(a[1]), int(a[2]), int(a[3]))
    elif job == 'gfine':
        info = job_gfine(root, a[0], int(a[1]), int(a[2]))
    elif job == 'colverify':
        info = job_colverify(root, a[0], int(a[1]), a[2], int(a[3]))
    elif job == 'linpair':
        info = job_linpair(root, int(a[0]))
    elif job == 'rough':
        info = job_rough(root, int(a[0]))
    else:
        raise ValueError(job)
    with open(root / 'jobs_C.jsonl', 'a') as f:
        f.write(json.dumps({'job': job, 'args': a, 's': round(time.perf_counter() - t0, 2), 'info': info, 't': time.strftime('%Y-%m-%d %H:%M:%S')}) + '\n')


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    os._exit(0)
