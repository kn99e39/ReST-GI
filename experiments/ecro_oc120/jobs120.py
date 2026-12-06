"""WL120 (OCQ v1) jobs: one job per call, atomic outputs, an existing output is skipped (resumable chains).

  python jobs120.py ROOT contract                     Stage B contract tests (stageB120)                         B/contract.json
  python jobs120.py ROOT mapbuild OBJ LAY ORDER       correspondence map at the canonical pose (OBJ sph | lens)  M/map_<OBJ>_<LAY>_o<ORDER>.npz
  python jobs120.py ROOT cpass VIEW SEEDIDX SPP        camera pass with recorded R1 event-2 reads, WL119B probes (pt, G candidates),
                                                      the OCQ engine (pt120, OCQ-x with external contracts, maps) and the class-1
                                                      dielectric-direct diagnostic, masks                         P/cp_<VIEW>_s<k>.npz
  python jobs120.py ROOT e1 OBJ                       input-interface estimand (first-event dielectric E1 at room patches)  C/e1_<OBJ>.npz
  python jobs120.py ROOT ref VIEW PASS SPP            Mitsuba path reference of a new fixture-view               A/ref_<VIEW>_p<k>.npy
  python jobs120.py ROOT bench                        cost microbenchmarks                                       E/bench.json

Seeds: seed120(kind, key, idx) = 1201000000 + base(kind) * 1e6 + (key % 997) * 1000 + idx; with OC120_DEV=1 every base is offset by +80
(development streams, disjoint from every primary stream); OC120_DEV must be set ('0' or '1').  Keys: views120.view_key (crc32 of the
view name mod 997, probed to be unique over the views) for the per-view kinds; crc32 of the object name for E1; 1 for contract / bench.
"""
import json, math, os, sys, time, zlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01b')); sys.path.insert(2, str(HERE.parent / 'ecro_d01'))
import tracer120 as T  # noqa: E402
import corr120 as CR  # noqa: E402
import tracer_b as TB  # noqa: E402
import common_b as CB  # noqa: E402
import common_d01 as C  # noqa: E402
import lens_b as LB  # noqa: E402

from views120 import (K, LEVELS, C1_LEVELS, ROT, SPH_G8, SPH_G3, SPH_G2, LENS_G4, LENS_G2, LENS_G1, SPH_LAYS,  # noqa: E402,F401
                       LENS_LAYS, MAPS_FULL, INTERACT, MAPS_REUSE, MAPS_REBUILT, VIEWS, NEW_FV, crc, seed_of, view_key,
                       dev_regime)

mi, dr = TB.mi, TB.dr
F, U, I32, B_ = TB.F, TB.U, TB.I32, TB.B_
RES = 256
DEV = dev_regime()
# camera buckets kept: total, R1 HIGH class 1 / 2 / 3, paths with a TIR event, the F4c (controlled re-entry) family
KEEP = [0, TB.B_ADDR + 3 + 0, TB.B_ADDR + 3 + 1, TB.B_ADDR + 3 + 2, TB.B_TIR, TB.B_FAM + TB.F_F4C]


def seed120(kind, key, idx=0):
    return seed_of(kind, key, idx, DEV)


def savez(fn, **kw):
    fn = Path(fn); fn.parent.mkdir(parents=True, exist_ok=True)
    tmp = fn.parent / f'.{fn.name}.tmp{os.getpid()}.npz'; np.savez(tmp, **kw); os.replace(tmp, fn)


def jdump(obj, fn):
    fn = Path(fn); fn.parent.mkdir(parents=True, exist_ok=True)
    tmp = fn.parent / f'.{fn.name}.tmp{os.getpid()}'; tmp.write_text(json.dumps(obj, indent=1)); os.replace(tmp, fn)


def lens_dir(root):
    d = Path(root) / 'lens'; d.mkdir(parents=True, exist_ok=True)
    return str(d)


# ------------------------------------------------------------------------------------------------ configurations and views
def cfg_of(fix):
    """Fixture configuration: WL119A / WL119B fixtures unchanged; LZ_rot (new: LZ rotated by ROT about its centre); S_l<li> (the
    WL119A C2 configuration of held-out light li: fixture sphere + that light alone)."""
    if fix in CB.FIX:
        return json.loads(json.dumps(CB.FIX[fix]))
    if fix == 'LZ_rot':
        c = json.loads(json.dumps(CB.FIX['LZ'])); c['object']['rot'] = dict(ROT)
        return c
    if fix.startswith('S_l'):
        li = int(fix[3:])
        return {'object': C.sphere_cfg('diel', C.FIX_SPHERE_C), 'lights': [C.c2_lights(160)[li]]}
    raise KeyError(fix)


def cam_of(cam, cfg):
    if cam == 'ZC':
        c, _ = CB.zoom_camera(cfg['object']['c'], cfg['lights'][0]['pos'], C.R_SPH)
        return c
    return cam


def obj_of(fix):
    return 'lens' if cfg_of(fix)['object']['shape'] == 'lens' else 'sph'


def canon_fix(obj):
    return 'LZ' if obj == 'lens' else 'S'


def pose_transform(fix):
    """(to_obj, from_obj) from the fixture's object pose to the canonical pose of its object (None for the canonical pose)."""
    cfg = cfg_of(fix); o = cfg['object']; obj = obj_of(fix)
    c_can = CB.FIX[canon_fix(obj)]['object']['c']
    rot = o.get('rot')
    if np.allclose(o['c'], c_can) and not rot:
        return None, None
    to_obj, from_obj, _ = CR.rigid(c_can, o['c'], rot['deg'] if rot else 0.0, rot['axis'] if rot else (0, 0, 1))
    return to_obj, from_obj


def map_path(root, obj, lay, order, at=None):
    """Canonical-pose map file, or (at = a translated fixture) the same map rebuilt in that fixture's scene (reuse control)."""
    tail = f'_at_{at}' if at else ''
    return Path(root) / 'M' / f'map_{obj}_{lay}_o{1 if order == "m1" else 0}{tail}.npz'


# ------------------------------------------------------------------------------------------------ jobs
def job_mapbuild(root, obj, lay, order, at=None):
    out = map_path(root, obj, lay, order, at)
    if out.exists():
        return
    ctx = T.Ctx120(cfg_of(at or canon_fix(obj)), 'V0', 32, root=lens_dir(root))
    lev, m = (SPH_LAYS if obj == 'sph' else LENS_LAYS)[lay]
    cm = CR.CorrMap(ctx, ctx.ior, lev, m, order=1 if order == 'm1' else 0)
    cm.save(out)
    print(f'map {obj} {lay} {order} at {at or "canonical"}: slots {cm.geo.nslot} bytes {cm.nbytes} build {cm.build_s:.2f}s '
          f'valid {cm.valid_frac:.4f}', flush=True)


def job_cpass(root, view, k, spp):
    out = Path(root) / 'P' / f'cp_{view}_s{k}.npz'
    if out.exists():
        return
    fix, cam, gvars, rec, mapsel, c1, role = VIEWS[view]
    cfg = cfg_of(fix); camv = cam_of(cam, cfg)
    t0 = time.perf_counter()
    ctx = T.Ctx120(cfg, camv, RES, root=lens_dir(root))
    seed = seed120('cam', view_key(view), k)
    o = ctx.camera_b(spp, seed, record=rec, launch_blocks=KEEP)
    rd = o['reads']; t1 = time.perf_counter()
    names, imgs, blks, timing = [], [], [], {'camera': t1 - t0}
    nl = o['n_launch']
    if gvars and (rd['cls'] == 2).any():
        pr = ctx.probe_reads(rd, gvars, seed120('probe', view_key(view), k), K=K)
        for v in gvars:
            r = pr[v[0]]; names.append(v[0]); imgs.append(r['img']); blks.append(r['blk'])
    t2 = time.perf_counter(); timing['wl119b_probes'] = t2 - t1
    diag = {}; aux = {}
    if ctx.ior is not None and (rd['cls'] == 2).any():
        maps = []
        if mapsel:
            obj = obj_of(fix)
            ctx_can = ctx if pose_transform(fix) == (None, None) and fix == canon_fix(obj) else T.Ctx120(cfg_of(canon_fix(obj)), 'V0', 32, root=lens_dir(root))
            to_obj, from_obj = pose_transform(fix)
            for (order, lay, _) in (MAPS_FULL if mapsel == 'full' else MAPS_REUSE)[obj]:
                cm = CR.CorrMap.load(ctx_can, map_path(root, obj, lay, order))
                ml = INTERACT.get((obj, order, lay), ()) if mapsel == 'full' else ()
                maps.append((f'{order}_{lay}', cm, to_obj, from_obj, ml))
            for (order, lay) in MAPS_REBUILT.get(fix, ()):            # reuse control: rebuilt in this scene, queried without transform
                maps.append((f'rb_{order}_{lay}', CR.CorrMap.load(ctx, map_path(root, obj, lay, order, at=fix)), None, None, ()))
        oc, diag, aux = ctx.ocq_reads(rd, seed120('ocq', view_key(view), k), K=K, levels=LEVELS, maps=maps)
        for nm, r in oc.items():
            names.append(nm); imgs.append(r['img']); blks.append(r['blk'])
    t3 = time.perf_counter(); timing['ocq'] = t3 - t2
    if c1 and (rd['cls'] == 1).any():
        c1o = ctx.c1_reads(rd, seed120('c1', view_key(view), k), K=K, levels=C1_LEVELS)
        for nm, r in c1o.items():
            names.append(nm); imgs.append(r['img']); blks.append(r['blk'])
    t4 = time.perf_counter(); timing['c1'] = t4 - t3
    cls, P = ctx.masks()
    th = ctx.through_floor() if ctx.obj_lens else np.full((RES, RES, 3), np.nan)
    pad = lambda b: np.concatenate([b, np.zeros((nl - b.shape[0],) + b.shape[1:])]) if b.shape[0] < nl else b
    savez(out, dec=o['dec'][..., KEEP, :].astype(np.float32), dec_keep=np.array(KEEP), launch_blk=o['launch_blk'].astype(np.float32),
          names=np.array(names), img=np.stack(imgs).astype(np.float32) if imgs else np.zeros((0, RES, RES, 2, 3), np.float32),
          blk=np.stack([pad(b) for b in blks]).astype(np.float32) if blks else np.zeros((0, nl, (RES // 8) ** 2, 2, 3), np.float32),
          n_reads=np.array([(rd['cls'] == 1).sum(), (rd['cls'] == 2).sum()]), diag=json.dumps(diag), timing=json.dumps(timing),
          rc=o['rc'].astype(np.float32), cls=cls, P=P.astype(np.float32), through=th.astype(np.float32), cfg=json.dumps(cfg),
          cam=json.dumps(camv), spp=spp, seed=seed, dev=int(DEV), view=view, launch_spp=np.array(o['launch_spp']),
          aux_names=np.array(sorted(aux)), aux_img=np.stack([aux[a] for a in sorted(aux)]).astype(np.float32) if aux
          else np.zeros((0, RES, RES, 3), np.float32))
    print(f'cpass {view} s{k}: reads c1 {(rd["cls"] == 1).sum()} c2 {(rd["cls"] == 2).sum()} variants {len(names)} '
          + ' '.join(f'{a} {b:.0f}s' for a, b in timing.items()), flush=True)


def job_ref(root, view, p, spp):
    out = Path(root) / 'A' / f'ref_{view}_p{p}.npy'
    if out.exists():
        return
    fix, cam, *_ = VIEWS[view]
    cfg = cfg_of(fix); camv = cam_of(cam, cfg)
    sc = mi.load_dict(T.scene_dict120(cfg, camv, RES, 1024, 0, 'path', root=lens_dir(root)))
    seed = seed120('ref', view_key(view), p)
    acc = np.zeros((RES, RES, 3)); n = 0
    for c in range(-(-spp // 1024)):
        s = min(1024, spp - c * 1024)
        acc += s * np.array(mi.render(sc, spp=s, seed=TB.s32(seed * 100003 + c)), np.float64); n += s
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f'.{out.name}.tmp{os.getpid()}.npy'; np.save(tmp, (acc / n).astype(np.float32)); os.replace(tmp, out)


def main():
    root = Path(sys.argv[1]); job = sys.argv[2]; a = sys.argv[3:]
    if job == 'mapbuild':
        job_mapbuild(root, a[0], a[1], a[2], a[3] if len(a) > 3 else None)
    elif job == 'cpass':
        job_cpass(root, a[0], int(a[1]), int(a[2]))
    elif job == 'ref':
        job_ref(root, a[0], int(a[1]), int(a[2]))
    elif job == 'contract':
        import stageB120 as SB
        SB.job_contract(root, seed120('contract', 1))
    elif job == 'e1':
        import e1_120 as E1
        E1.job_e1(root, a[0], seed120('e1', crc(a[0])))
    elif job == 'bench':
        import bench120 as BE
        BE.job_bench(root, seed120('bench', 1))
    else:
        raise SystemExit(f'unknown job {job}')


if __name__ == '__main__':
    t0 = time.perf_counter()
    main()
    print(f'job done {time.perf_counter() - t0:.1f}s', flush=True)
    os._exit(0)
