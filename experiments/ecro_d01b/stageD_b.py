"""WL119B (D01B) Stage D jobs (one job per call; atomic outputs; existing outputs skipped). ROOT/wl119a links the WL119A run root.

  python stageD_b.py ROOT table FIX LAYOUT SUB REP NLAMB NGLASS    fixture-light R1 table (tracer_b.Ctx.build_table)    D/tab_*.npz
  python stageD_b.py ROOT gtable FIX LEVEL M REP NGLASS           object outer-surface table at (level, m) (+ room rows)  D/gtab_*.npz
  python stageD_b.py ROOT probe VIEW SEEDIDX SPP                  camera pass with reads + table readouts + probes      D/pr_<VIEW>_s<k>.npz
  python stageD_b.py ROOT nullro SEEDIDX SPP                      null-interface readouts on M@V0 (R1: M tables; R1n: N tables) D/null_s<k>.npz
  python stageD_b.py ROOT gtablecfg LI LEVEL M REP NGLASS         candidate table (level, m) of held-out light LI (+ room rows) D/gtab_l<LI>_L*_m*_r*.npz
  python stageD_b.py ROOT dval LI VIEW LEVEL M SEEDIDX SPP        candidate validation readout pass (held-out light LI)  D/dval_l<LI>_<VIEW>_L*_m*_s<k>.npz
  python stageD_b.py ROOT hoattr LI VIEW SEEDIDX SPP              held-out replication of the table attribution: WL119A coarse and SPR
                                                                  C2 tables of held-out light LI read on the same paths   D/hoattr_l<LI>_<VIEW>_s<k>.npz
  python stageD_b.py ROOT ecam TAG LI VIEW SEEDIDX SPP            Stage E descriptive camera check of a fitted table    E/ecam_<TAG>_l<LI>_<VIEW>_s<k>.npz

VIEW names a fixture-view and its probe set (VIEWS); for dval / hoattr / ecam it is 'V0' or 'ZC' (the light's caustic zoom,
common_b.zoom_camera). Probes: tracer_b.Ctx.probe_reads (common random numbers across variants, bounded
rejection under the table validity rule with 8 rounds x 8 tries = 64 candidate draws); every variant uses K = 4 samples per read, so
a view's variants run in one K group and every probe type of a read shares the candidate and walk lanes (all Stage D contrasts are CRN
contrasts); actual tables are read on the same camera paths with layout-aware lookups (length-asserted). Per-launch 8 x 8-block sums of
every image are stored for launch-jackknife standard errors.

Seeds (seed_of): 1191000000 + base(kind) * 1e6 + (key % 997) * 1000 + replica / camera seed index; kinds table 41, gtable 42, probe 43
(probe views, dval, ecam), null 44, probe_rng 45, hoattr 46 (the held-out attribution camera passes: independent of every dval / ecam
pass, key 2 li + view index). gtablecfg keys: gtablecfg_key (unique for held-out lights 128-159 x levels {1, 4, 8} x m {1, 4, 16};
asserted at import), replacing li * 37 + 5 level + m, which gave (level 1, m 16) and (level 4, m 1) of a light the same seed."""
import json, os, sys, time, zlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa: E402
import common_b as CB  # noqa: E402

RES = 256
# probe variants (name, level, m, mode, read class, K): K = 4 for every variant (one K group per view -> common random numbers across all
# probe types of a read: every contrast e_S, e_A, e_I, Aloc and SA - pt shares the candidate and walk lanes)
SPH_C2 = [('pt', 1, 1, 'pt', 2, 4), ('S_coarse', 1, 1, 'S', 2, 4), ('S_spr', 4, 1, 'S', 2, 4),
          ('A_coarse_m1', 1, 1, 'A', 2, 4), ('A_spr_m1', 4, 1, 'A', 2, 4), ('Aloc_m1', 1, 1, 'Aloc', 2, 4),
          ('A_coarse_m4', 1, 4, 'A', 2, 4), ('A_spr_m4', 4, 4, 'A', 2, 4),
          ('SA_coarse_m1', 1, 1, 'SA', 2, 4), ('SA_spr_m1', 4, 1, 'SA', 2, 4), ('SA_coarse_m4', 1, 4, 'SA', 2, 4), ('SA_spr_m4', 4, 4, 'SA', 2, 4)]
SPH_C2_COND = [('S_f8', 8, 1, 'S', 2, 4), ('SA_f8_m1', 8, 1, 'SA', 2, 4), ('SA_f8_m4', 8, 4, 'SA', 2, 4), ('A_coarse_m16', 1, 16, 'A', 2, 4),
               ('SA_coarse_m16', 1, 16, 'SA', 2, 4), ('SA_spr_m16', 4, 16, 'SA', 2, 4)]
LENS_C2 = [('pt', 1, 1, 'pt', 2, 4), ('S_L72', 1, 1, 'S', 2, 4), ('S_L72x4', 4, 1, 'S', 2, 4), ('A_L72_m1', 1, 1, 'A', 2, 4),
           ('Aloc_m1', 1, 1, 'Aloc', 2, 4), ('SA_L72_m1', 1, 1, 'SA', 2, 4), ('SA_L72x4_m1', 4, 1, 'SA', 2, 4), ('SA_L72_m4', 1, 4, 'SA', 2, 4),
           ('SA_L72x4_m4', 4, 4, 'SA', 2, 4)]
ROOM_C1 = [('pt1', 1, 1, 'pt1', 1, 4), ('S1_25cm', 1, 1, 'S1', 1, 4), ('S1_6cm', 4, 1, 'S1', 1, 4)]
# fixture-view -> (fixture, camera, probe variants, record mode, WL119A / WL119B tables read on the same paths)
WL_TABLES_S = [('wl119a/C/tab_S_sub1_r0.npz', {'sub': 1, 'level': 1}), ('wl119a/C/tab_S_sub1_r1.npz', {'sub': 1, 'level': 1}),
               ('wl119a/C/tab_S_sub4_r0.npz', {'sub': 4, 'level': 1}), ('wl119a/C/tab_S_sub4_r1.npz', {'sub': 4, 'level': 1}),
               ('wl119a/C/tab_S_spr_sub1_r0.npz', {'sub': 1, 'level': 4}), ('wl119a/C/tab_S_spr_sub1_r1.npz', {'sub': 1, 'level': 4})]
LZ_TABLES = [('D/tab_LZ_coarse_sub1_r0.npz', {'sub': 1, 'level': 1}), ('D/tab_LZ_coarse_sub1_r1.npz', {'sub': 1, 'level': 1})]
VIEWS = {
    'S_V0': ('S', 'V0', SPH_C2, 'c2', WL_TABLES_S),
    'S_VCS': ('S', 'VCS', SPH_C2 + ROOM_C1, 'c12', WL_TABLES_S),     # + class-1 floor probes (25 cm vs 6.25 cm cells)
    'S_VCC': ('S', 'VCC', SPH_C2, 'c2', WL_TABLES_S),
    'S105_V0': ('S105', 'V0', SPH_C2, 'c2', []),
    'LZ_V0': ('LZ', 'V0', LENS_C2, 'c2', LZ_TABLES),
    'LZ_VCL': ('LZ', 'VCL', ROOM_C1, 'c12', LZ_TABLES),
    'LZ_VTL': ('LZ', 'VTL', ROOM_C1, 'c12', LZ_TABLES),
    'S_moved_V0': ('S_moved', 'V0', [v for v in SPH_C2 if v[0] in ('pt', 'SA_coarse_m1', 'SA_spr_m1', 'SA_coarse_m4', 'SA_spr_m4')], 'c2', []),
    'S_V0_cond': ('S', 'V0', SPH_C2_COND + [('pt', 1, 1, 'pt', 2, 4)], 'c2', []),
    'S_VCS_cond': ('S', 'VCS', SPH_C2_COND + [('pt', 1, 1, 'pt', 2, 4)], 'c2', []),
    'S_VCC_cond': ('S', 'VCC', SPH_C2_COND + [('pt', 1, 1, 'pt', 2, 4)], 'c2', []),
}
BLOCK_BUCKETS = None     # filled from tracer_b at run time (R1 HIGH by address class, R1 HIGH, total)


def seed_of(kind, a, b=0):
    """WL119B Stage D seed: 1191000000 + base(kind) * 1e6 + (a % 997) * 1000 + b (see the module docstring for the kinds and keys)."""
    base = {'table': 41, 'gtable': 42, 'probe': 43, 'null': 44, 'probe_rng': 45, 'hoattr': 46}[kind]
    return 1191000000 + base * 1000000 + (int(a) % 997) * 1000 + int(b)


GT_LIGHTS = range(128, 160)          # held-out C2 lights (the only lights with candidate tables of their own configuration)
GT_LEVELS = (1, 4, 8)                # object grid levels of the candidates (coarse, SPR, f8)
GT_MS = (1, 4, 16)                   # angular sub-bins per ECRO bin of the candidates


def gtablecfg_key(li, level, m):
    """Seed key of the candidate table (level, m) of held-out light li: 100 + 9 (li - 128) + 3 i_level + i_m, in 100..387 (< 997, so
    seed_of's '% 997' keeps every key distinct across lights, levels and sub-bins; pre-freeze correction D10). The former key
    li * 37 + 5 level + m gave coarse_m16 (1, 16) and spr_m1 (4, 1) the same seed for every light; crc32(f'{li}|{level}|{m}') % 997
    would collide too ((128, 4, 1) = (130, 8, 4); (128, 8, 1) = (129, 4, 16) = (130, 8, 1)). The probe pilot built gtablecfg 128 4 4
    with the former key 772, which no key of this rule uses: no primary candidate table repeats a pilot table's random stream."""
    if li not in GT_LIGHTS or level not in GT_LEVELS or m not in GT_MS:
        raise ValueError(f'gtablecfg: light {li} / level {level} / m {m} outside the held-out candidate grid')
    return 100 + 9 * (li - 128) + 3 * GT_LEVELS.index(level) + GT_MS.index(m)


_gk = [gtablecfg_key(li, lv, m) for li in GT_LIGHTS for lv in GT_LEVELS for m in GT_MS]
assert len(set(k % 997 for k in _gk)) == len(_gk), 'gtablecfg seed keys collide'
del _gk


def savez(fn, **kw):
    fn = Path(fn); fn.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(fn) + '.tmp.npz'); np.savez(tmp, **kw); os.replace(tmp, fn)


def lens_dir(root):
    return str(Path(root) / 'C')


def fix_cfg(fix, layout='coarse'):
    cfg = json.loads(json.dumps(CB.FIX[fix]))
    if layout != 'coarse':
        cfg['layout'] = layout
    return cfg


def blocks(img, res=RES, bs=8):
    """[res, res, ...] -> [n_blocks, ...] 8 x 8 block sums."""
    sh = img.shape[2:]
    return img.reshape(res // bs, bs, res // bs, bs, *sh).sum((1, 3)).reshape((res // bs) ** 2, *sh)


def job_table(root, fix, layout, sub, rep, nl, ng):
    import tracer_b as TB
    fn = root / 'D' / f'tab_{fix}_{layout}_sub{sub}_r{rep}.npz'
    if fn.exists():
        return
    ctx = TB.Ctx(fix_cfg(fix, layout), None, 32, root=lens_dir(root))
    tab = ctx.build_table(nl, seed_of('table', zlib.crc32(f'{fix}|{layout}|{sub}'.encode()), rep), sub=sub, glass_samples=ng)
    savez(fn, T=tab['T'], D=tab['D'], F1=tab['F1'], cnt=tab['cnt'], sub=sub)


def job_gtable(root, fix, level, m, rep, ng):
    """Candidate output representation (object cells at `level`, m sub-bins) for the fixture light; room rows from the WL119A coarse
    table of the same replica index (replicated over sub-bins; Lambert rows are isotropic)."""
    import tracer_b as TB
    fn = root / 'D' / f'gtab_{fix}_L{level}_m{m}_r{rep}.npz'
    if fn.exists():
        return
    ctx = TB.Ctx(fix_cfg(fix), None, 32, root=lens_dir(root))
    g = ctx.build_glass_table(level, m, ng, seed_of('gtable', zlib.crc32(f'{fix}|{level}|{m}'.encode()), rep))
    room = np.load(root / 'wl119a' / 'C' / f'tab_{fix}_sub1_r{rep}.npz')['T'][:ctx.L.NRECT]
    room = np.repeat(room[:, :, None, :], m, axis=2).reshape(ctx.L.NRECT, C.NB * m, 3)
    savez(fn, T=np.concatenate([room, g['T']]).astype(np.float32), cnt=g['cnt'], level=level, m=m, sub=1)


def job_probe(root, view, k, spp):
    import tracer_b as TB
    fix, cam, variants, rec, tabs = VIEWS[view]
    fn = root / 'D' / f'pr_{view}_s{k}.npz'
    if fn.exists():
        return
    t0 = time.perf_counter()
    cfg = fix_cfg(fix)
    ctx = TB.Ctx(cfg, cam, RES, root=lens_dir(root))
    tl = []
    for path, spec in tabs:
        z = np.load(root / path)
        tl.append(dict(spec, T=np.ascontiguousarray(z['T'], np.float32).ravel()))
    seed = seed_of('probe', zlib.crc32(view.encode()), k)
    bk = [TB.B_TOTAL, TB.B_ADDR + 3 + 0, TB.B_ADDR + 3 + 1, TB.B_ADDR + 3 + 2]          # total, R1 HIGH by address class 1 / 2 / 3
    o = ctx.camera_b(spp, seed, tables=tl, record=rec, launch_blocks=bk)
    rd = o['reads']
    pr = ctx.probe_reads(rd, [v[:5] for v in variants], seed_of('probe_rng', zlib.crc32(view.encode()), k), K=1) if False else None
    imgs = {}; blks = {}; exh = {}
    # variants with K > 1 are run with their own K (common random numbers within a K group)
    for Kv in sorted(set(v[5] for v in variants)):
        vs = [v[:5] for v in variants if v[5] == Kv]
        res_ = ctx.probe_reads(rd, vs, seed_of('probe_rng', zlib.crc32(view.encode()), k), K=Kv)
        for name, r in res_.items():
            imgs[name] = r['img'].astype(np.float32); blks[name] = r['blk'].astype(np.float32); exh[name] = r['exhausted']
    cls, P = ctx.masks()
    th = ctx.through_floor() if cfg['object']['shape'] == 'lens' else np.full((RES, RES, 3), np.nan, np.float32)
    keep = [TB.B_TOTAL, TB.B_EMITVIS] + [TB.B_RULE + 6 + q for q in range(6)] + [TB.B_ADDR + 3 + c for c in range(3)]
    savez(fn, dec=o['dec'][..., keep, :].astype(np.float32), dec_keep=np.array(keep), rd=o.get('rd', np.zeros(0)).astype(np.float32),
          tabs=np.array([t[0] for t in tabs]), launch_blk=o['launch_blk'].astype(np.float32), launch_blk_buckets=np.array(bk),
          launch_rd_blk=o.get('launch_rd_blk', np.zeros(0)).astype(np.float32),
          probe_img=np.stack([imgs[v[0]] for v in variants]), probe_blk=np.stack([blks[v[0]] for v in variants]),
          probe_names=np.array([v[0] for v in variants]), probe_exhausted=np.array([exh[v[0]] for v in variants]),
          n_reads=np.array([int((rd['cls'] == c).sum()) for c in (1, 2)]), zneg_frac=np.array(float(rd['zneg'][rd['cls'] == 2].mean()) if (rd['cls'] == 2).any() else -1.0),
          cls=cls, P=P, through=th.astype(np.float32), cfg=json.dumps(cfg), cam=cam, spp=spp, seed=seed, s=time.perf_counter() - t0)


def job_nullro(root, k, spp):
    """Null-interface readouts on M@V0: [M coarse r0, r1] read at the R1 event-2 vertex (null object = an event, its own tables) and
    [N coarse r0, r1] read at the R1n event-2 vertex (null object transparent for addresses)."""
    import tracer_b as TB
    fn = root / 'D' / f'null_s{k}.npz'
    if fn.exists():
        return
    ctx = TB.Ctx(fix_cfg('M'), 'V0', RES, root=lens_dir(root))
    seed = seed_of('null', 7, k)
    out = {}
    for rule, tabs in (('R1', ['D/tab_M_coarse_sub1_r0.npz', 'D/tab_M_coarse_sub1_r1.npz']), ('R1n', ['D/tab_N_coarse_sub1_r0.npz', 'D/tab_N_coarse_sub1_r1.npz'])):
        tl = []
        for path in tabs:
            z = np.load(root / path)
            spec = {'sub': 1, 'level': 1, 'T': np.ascontiguousarray(z['T'], np.float32).ravel()}
            if path.startswith('D/tab_N'):
                spec['room_only'] = True
            tl.append(spec)
        bk = [TB.B_TOTAL] + [TB.B_ADDR + TB.RULES.index(rule) * 3 + c for c in range(3)]
        o = ctx.camera_b(spp, seed, tables=tl, read_rule=rule, launch_blocks=bk)
        out[rule] = o
    savez(fn, dec=out['R1']['dec'].astype(np.float32), rd_R1=out['R1']['rd'].astype(np.float32), rd_R1n=out['R1n']['rd'].astype(np.float32),
          blk_R1=out['R1']['launch_blk'].astype(np.float32), blk_R1n=out['R1n']['launch_blk'].astype(np.float32),
          rdblk_R1=out['R1']['launch_rd_blk'].astype(np.float32), rdblk_R1n=out['R1n']['launch_rd_blk'].astype(np.float32), spp=spp, seed=seed)


def c2_cfg(root, li):
    """The WL119A C2 configuration of light li (sphere fixture + that light alone)."""
    return json.loads((Path(root) / 'wl119a' / f'cfg_C2_S_l{li}.json').read_text())[0]


def c2_oracle(root, li, rep):
    """WL119A C2 oracle HIGH table of light li, replica rep (ECRO coarse layout) [N, NB, 3]."""
    z = np.load(Path(root) / 'wl119a' / 'C2_S' / f'lt_{li // 8:04d}_r{rep}.npz')
    return np.asarray(z['f'][li % 8], np.float32)


# WL119A C2 light-table sets of the smooth-glass sphere per layout: (set name, sphere grid level of the table spec)
WL_C2_SETS = {'coarse': ('C2_S', 1), 'spr': ('C2s_S', 4)}


def wl119a_c2_table(root, li, rep, layout):
    """WL119A C2 per-light oracle HIGH table of light li, replica rep, on the ECRO layout ('coarse': set C2_S, sphere cells at level 1,
    the table c2_oracle returns) or on the SPR layout ('spr': set C2s_S, level 4): f[li % 8] of <set>/lt_<li // 8>_r<rep>.npz
    (stageC_d01 lighttab, built in the single-light scene of light li). Rows: the NRECT room rectangle patches (the same in both
    layouts; Lambert, isotropic) then the sphere cells iphi + (8 level) iz of the 8 level x 4 level grid, 64 ECRO bins of the cell's
    patch-centre frame, RGB: the layout tracer_b.Ctx._lookup reads with the spec {'sub': 1, 'level': level} on the coarse-layout camera
    context of c2_cfg (_check_table asserts the length). Checked before use (RuntimeError otherwise): the file's group configuration
    holds at li % 8 the light of the WL119A per-light configuration cfg_<set>_l<li>.json, with the same object and the set's layout;
    that light and object equal c2_cfg(root, li) (the camera configuration, coarse layout); the table has common_d01.Layout(...).N rows.
    Returns (T [N, 64, 3] float32, level)."""
    sset, lev = WL_C2_SETS[layout]
    w = Path(root) / 'wl119a'
    z = np.load(w / sset / f'lt_{li // 8:04d}_r{rep}.npz')
    grp = json.loads(str(z['cfg']))
    one = json.loads((w / f'cfg_{sset}_l{li}.json').read_text())
    cam = c2_cfg(root, li)
    lay = lambda c: c.get('layout', 'coarse')
    ok = (len(one) == 1 and len(one[0]['lights']) == 1 and lay(one[0]) == layout and lay(grp) == layout and lay(cam) == 'coarse'
          and grp['lights'][li % 8] == one[0]['lights'][0] == cam['lights'][0] and grp['object'] == one[0]['object'] == cam['object'])
    if not ok:
        raise RuntimeError(f'WL119A {sset} table of light {li} (r{rep}): light, object or layout differs from cfg_{sset}_l{li}.json / c2_cfg')
    T = np.asarray(z['f'][li % 8], np.float32)
    n = C.Layout(one[0]).N
    if T.shape != (n, C.NB, 3):
        raise RuntimeError(f'WL119A {sset} table of light {li} (r{rep}): shape {T.shape} != ({n}, {C.NB}, 3)')
    return T, lev


def view_cam(cfg, view):
    if view == 'V0':
        return 'V0'
    cam, _ = CB.zoom_camera(cfg['object']['c'], cfg['lights'][0]['pos'], C.R_SPH)
    return cam


def job_gtablecfg(root, li, level, m, rep, ng):
    """Candidate output table (object cells at `level`, m sub-bins) for the C2 configuration of held-out light li; room rows from the
    WL119A C2 oracle table of the same light and replica (Lambert rows are isotropic; replicated over sub-bins). Seed:
    seed_of('gtable', gtablecfg_key(li, level, m), rep) (distinct for every light, candidate and replica)."""
    import tracer_b as TB
    fn = root / 'D' / f'gtab_l{li}_L{level}_m{m}_r{rep}.npz'
    if fn.exists():
        return
    cfg = c2_cfg(root, li)
    ctx = TB.Ctx(cfg, None, 32, root=lens_dir(root))
    g = ctx.build_glass_table(level, m, ng, seed_of('gtable', gtablecfg_key(li, level, m), rep))
    room = c2_oracle(root, li, rep)[:ctx.L.NRECT]
    room = np.repeat(room[:, :, None, :], m, axis=2).reshape(ctx.L.NRECT, C.NB * m, 3)
    savez(fn, T=np.concatenate([room, g['T']]).astype(np.float32), cnt=g['cnt'], level=level, m=m, sub=1)


def readout_pass(root, cfg, view, tables, seed, spp):
    """Camera pass on a C2 configuration with table readouts (R1 event-2 vertex): readouts by x2 class, the camera's own R1 HIGH by
    address class, per-launch block sums of both, masks."""
    import tracer_b as TB
    ctx = TB.Ctx(cfg, view_cam(cfg, view), RES, root=lens_dir(root))
    bk = [TB.B_TOTAL, TB.B_ADDR + 3 + 0, TB.B_ADDR + 3 + 1, TB.B_ADDR + 3 + 2]
    o = ctx.camera_b(spp, seed, tables=tables, launch_blocks=bk)
    cls, P = ctx.masks()
    keep = [TB.B_TOTAL, TB.B_EMITVIS] + [TB.B_RULE + 6 + q for q in range(6)] + [TB.B_ADDR + 3 + c for c in range(3)]
    return dict(dec=o['dec'][..., keep, :].astype(np.float32), dec_keep=np.array(keep), rd=o['rd'].astype(np.float32),
                miss=np.asarray(o.get('miss', np.zeros(len(tables)))), launch_blk=o['launch_blk'].astype(np.float32),
                launch_rd_blk=o.get('launch_rd_blk', np.zeros(0)).astype(np.float32), blk_buckets=np.array(bk), cls=cls, P=P, spp=spp, seed=seed)


def job_dval(root, li, view, level, m, k, spp):
    """D candidate validation on an independent configuration: candidate tables (2 replicas) and the WL119A coarse oracle tables
    (2 replicas) read on the same paths (V0 or the light's caustic zoom 'ZC')."""
    fn = root / 'D' / f'dval_l{li}_{view}_L{level}_m{m}_s{k}.npz'
    if fn.exists():
        return
    cfg = c2_cfg(root, li)
    tl = []
    for rep in (0, 1):
        z = np.load(root / 'D' / f'gtab_l{li}_L{level}_m{m}_r{rep}.npz')
        tl.append({'sub': 1, 'level': level, 'm': m, 'T': np.ascontiguousarray(z['T'], np.float32).ravel()})
    for rep in (0, 1):
        tl.append({'sub': 1, 'level': 1, 'T': np.ascontiguousarray(c2_oracle(root, li, rep), np.float32).ravel()})
    out = readout_pass(root, cfg, view, tl, seed_of('probe', li * 13 + (0 if view == 'V0' else 7) + level * 101 + m, k), spp)
    savez(fn, **out, tables=np.array(['cand_r0', 'cand_r1', 'oracle_coarse_r0', 'oracle_coarse_r1']))


HO_VIEWS = ('V0', 'ZC')                                          # held-out attribution views (analyzeD_b.HO_VIEWS: their ROIs)
HO_TABLES = ('coarse_r0', 'coarse_r1', 'spr_r0', 'spr_r1')      # tables read by job_hoattr, in this order


def job_hoattr(root, li, view, k, spp):
    """Held-out replication of the Stage D table attribution (descriptive, selection-independent; synthesis #8(g)): one camera pass on
    the WL119A C2 configuration of held-out light li (c2_cfg; view 'V0' or the light's caustic zoom 'ZC'), camera seed index k, reading
    four tables on the same paths at the R1 event-2 vertex: the WL119A coarse C2 table (C2_S, level 1) replicas r0 / r1 and the WL119A
    SPR C2 table (C2s_S, level 4) replicas r0 / r1 (wl119a_c2_table: room rows included, layout checked). Seed: seed_of('hoattr',
    2 li + view index, k), independent of every dval / ecam pass. Stores the readout_pass arrays of job_dval (per-launch 8 x 8-block
    sums of the camera buckets and of the readouts by x2 class, readout images, masks) plus the table names (HO_TABLES), levels and
    sources; analyzeD_b.heldout_attribution reads table replica k on seed k against the camera's own R1 class-2 HIGH."""
    if view not in HO_VIEWS:
        raise ValueError(f'hoattr: view {view} not in {HO_VIEWS}')
    fn = root / 'D' / f'hoattr_l{li}_{view}_s{k}.npz'
    if fn.exists():
        return
    cfg = c2_cfg(root, li)
    tl, src = [], []
    for layout in ('coarse', 'spr'):
        for rep in (0, 1):
            T, lev = wl119a_c2_table(root, li, rep, layout)
            tl.append({'sub': 1, 'level': lev, 'T': np.ascontiguousarray(T, np.float32).ravel()})
            src.append(f'wl119a/{WL_C2_SETS[layout][0]}/lt_{li // 8:04d}_r{rep}.npz:f[{li % 8}]')
    out = readout_pass(root, cfg, view, tl, seed_of('hoattr', 2 * li + HO_VIEWS.index(view), k), spp)
    savez(fn, **out, tables=np.array(HO_TABLES), table_levels=np.array([t['level'] for t in tl]), table_src=np.array(src),
          li=li, view=view)


def job_ecam(root, tag, li, view, k, spp):
    """Stage E descriptive camera check: the fitted table of `tag` for held-out light li and the WL119A C2 oracle tables read on the
    same paths."""
    fn = root / 'E' / f'ecam_{tag}_l{li}_{view}_s{k}.npz'
    if fn.exists():
        return
    cfg = c2_cfg(root, li)
    tl = [{'sub': 1, 'level': 1, 'T': np.ascontiguousarray(np.load(root / 'E' / f'tab_{tag}_l{li}.npz')['T'], np.float32).ravel()}]
    for rep in (0, 1):
        tl.append({'sub': 1, 'level': 1, 'T': np.ascontiguousarray(c2_oracle(root, li, rep), np.float32).ravel()})
    out = readout_pass(root, cfg, view, tl, seed_of('probe', 7919 + li * 13 + (0 if view == 'V0' else 7), k), spp)
    savez(fn, **out, tables=np.array(['fit', 'oracle_coarse_r0', 'oracle_coarse_r1']))


if __name__ == '__main__':
    root = Path(sys.argv[1]); job = sys.argv[2]; a = sys.argv[3:]
    t0 = time.perf_counter()
    if job == 'table':
        job_table(root, a[0], a[1], int(a[2]), int(a[3]), int(a[4]), int(a[5]))
    elif job == 'gtable':
        job_gtable(root, a[0], int(a[1]), int(a[2]), int(a[3]), int(a[4]))
    elif job == 'probe':
        job_probe(root, a[0], int(a[1]), int(a[2]))
    elif job == 'nullro':
        job_nullro(root, int(a[0]), int(a[1]))
    elif job == 'gtablecfg':
        job_gtablecfg(root, int(a[0]), int(a[1]), int(a[2]), int(a[3]), int(a[4]))
    elif job == 'dval':
        job_dval(root, int(a[0]), a[1], int(a[2]), int(a[3]), int(a[4]), int(a[5]))
    elif job == 'hoattr':
        job_hoattr(root, int(a[0]), a[1], int(a[2]), int(a[3]))
    elif job == 'ecam':
        job_ecam(root, a[0], int(a[1]), a[2], int(a[3]), int(a[4]))
    else:
        raise ValueError(job)
    with open(root / 'jobs_D.jsonl', 'a') as f:
        f.write(json.dumps({'job': job, 'args': a, 's': round(time.perf_counter() - t0, 2), 't': time.strftime('%Y-%m-%d %H:%M:%S')}) + '\n')
    sys.stdout.flush()
    os._exit(0)
