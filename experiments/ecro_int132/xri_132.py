"""WL132 work package xri_132: reconstruction subsystem adapter (Amendment 1; plan docs/plans/UNIFIED_ECRO_FRAMEWORK_WL132.md section 8).

The qualified WL118A reconstruction code (experiments/ecro_recon_xri/recon_xri.py, experiments/ecro_rep117/pipe_r117.py and the
54 imported Denoising Track files) is imported UNCHANGED. Nothing here edits it, its checkpoints, operators, descriptors or rules.

Contents
  1. Bundle format (stdlib + numpy only; importable on the new AND the legacy stack). A hashed state bundle `<stem>.npz` +
     `<stem>.json` (schema wl132-state-bundle-1): IFACE132 frame record (components / events / frame_xri / provenance), optional
     4 x 4 lattice guide lanes, revisions, labels. sha256 of the npz file and of every array (dtype, shape, bytes); the reader refuses
     any mismatch. Produced by the legacy D01 process (d01_guides132.py), consumed by the XRI process as labelled out-of-scene
     diagnostics (D01 has no scene-bound reconstruction checkpoint, plan 8.2).
  Shared XRI slot mapping (xri_slot_of / xri_mapping_from_events; plan 8.1, the optical_132.xri_mapping rule) and iface_frame_check.
  2. (new stack, loaded lazily on first use of the names below; PEP 562 module __getattr__)
     LR3Renderer132     renderer adapter for integrated LR3 frames (lr3_132.LR3Backend.frame: E1 / E2 / HIGH + EMIT), frame(cam, spp, sd)
                        -> (9, H, W) [E1, E2, HIGH] like rtlr3_r117.Runtime, extended revision tuple, guides() with the native lattice
                        statements (rtlr3_r117.guide_lanes / guide_post, unchanged) and R1 / R1' / R1D'.
     BundleRenderer132  renderer adapter over a D01 state bundle (frame and guide lanes from the legacy process).
     ReconPipeline132 / ResearchPipeline132   recon_xri.ReconPipeline / ResearchPipeline extended by an explicit adapter registry
                        (scene_of132), per-slot guide revisions (plan 8.3), a renderer-transport binding check with an explicit
                        cross_binding flag (no silent bypass), EMIT composition after reconstruction (render132).
     raw_overhead()     WL118A RAW-overhead method (v_rawqc_xri statements): A0 / A1 = Main's own native frame, Q = historical public
                        RAW, B = WL132 public RAW, plus I = the integrated adapter frame; all 120 orders of the 5 labels, block
                        bootstrap of ratios of medians, exclusivity gate, recording counts, validity block.

Comparison groups: A historical native (rtlr3_r117 through recon_xri unchanged), B integrated native (LR3Renderer132 with the native
table), C integrated H2 (functional ECROH2 state; cross_binding), D H2 + optical (D01 bundles; diagnostics only).
EVIDENCE RULE: group A vs group B is evidence only from SEPARATE processes (`--stageB-groupAB`: A and B each alone in its own process,
hashed outputs, numpy-only comparison in a third step; plus an A2 cross-process reproducibility control). The selftest's phase A / Q1
comparisons open both renderers in ONE process, where E1 / E2 depend on call history (rel L1 up to 4.7e-5, cause not isolated): they are
labelled in-process smoke (`inproc_smoke_checks` A_inproc_*, recorded but NON-GATING: they do not enter all_checks_pass or
any exit code), not evidence.

R0 convention (IFACE132): EMIT = 0 events (added after reconstruction, never reconstructed), LOW = events 1-2 (E1 + E2), HIGH = events
>= 3. The XRI frame keeps the historical slot order [E1, E2, HIGH].

R1 semantics (plan 8.2). Native R1 = the scalar table lookup B[patch, bin(-d)] at the primary vertex (native guide statements).
R1' = the H2 outgoing functional evaluated at (x1, -d): bin and within-bin (tz, tp) of -d in the patch frame (lr3_132.within_bin
relative to the native bin), spatial hats h~_s at x1 (core132.Chart.hats, active-node rule), plus the broadcast Q/P tail:
    R1'(x1, -d) = sum_s h~_s(x1) sum_a g_a(tz, tp) b_single[p, s, bin, a] + tail[p, bin].
R1D' = the same derangement as native D (within-object patch permutation, common_r116.shape_permutation(POBJ, 116990001)) applied to
the state rows; the evaluation point (hats / bin / alpha of patch p) is unchanged, exactly as native D reads B[perm][p, bin].
On a native transport the default R1 is the native lane; on an H2 transport the default is R1' (never the bin-mean table silently).

  python xri_132.py --selftest                      (new stack)  -> results/int132/dev/xri_132_selftest.json
  python xri_132.py --raw-overhead                  (new stack; full WL118A-method measurement, 12 + 120 blocks, exclusivity gate;
                                                      NOT run by the work package) -> results/int132/dev/xri_132_rawqc_lr3.json
  python xri_132.py --stageB-groupAB --out DIR      (new stack; Stage B protocol B5: group A / A2 / B in separate processes, WL118A LR3
                                                      configuration (640 x 360, LG01, spp 1 / 4, WL117 eval fresh seeds, splitmix launch
                                                      rule, replicates 0-7, realization 0); DIR/groupAB_result.json, 'pass' flag; exit 1
                                                      unless pass. Options --views --spp --reps --realizations --no-A2 --prune-arrays)
  python xri_132.py --groupAB-compare --out DIR     (re-run the numpy-only comparison step on an existing DIR)
  The selftest driver exits 1 when a child fails / times out, a part is missing, or the merged all_checks_pass is false.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
OUT_DEV = REPO / 'results' / 'int132' / 'dev'
STORE_DEFAULT = r'C:\Projects\restgi_artifacts\ecro_recon_xri\store'
LAUNCH_MUL = 1000003                       # recon_xri.main_launch_state: launch state = seed * 1000003

# ======================================================================================================================= 1. bundles
BUNDLE_SCHEMA = 'wl132-state-bundle-1'
LANE_NAMES_BASE = ('ok', 't', 'n0', 'n1', 'n2', 'a0', 'a1', 'a2')
LANE_NAMES_EDIR = ('ew', 'e0', 'e1', 'e2')
LANE_NAMES_R1 = ('rw', 'r0', 'r1', 'r2')


class BundleIntegrityError(ValueError):
    """A bundle whose files or arrays do not match the recorded sha256 / schema; never consumed."""


def array_sha256(a):
    """sha256 over dtype, shape and C-order bytes (container independent)."""
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype.str).encode()); h.update(str(tuple(a.shape)).encode()); h.update(a.tobytes())
    return h.hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def _np(x):
    if hasattr(x, 'detach'):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _write_npz_deterministic(path, arrays):
    """npz with fixed member order and zip timestamps (stored, uncompressed): identical arrays -> identical file bytes."""
    tmp = Path(str(path) + '.tmp')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_STORED) as z:
        for k in sorted(arrays):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.ascontiguousarray(arrays[k]), allow_pickle=False)
            zi = zipfile.ZipInfo(k + '.npy', date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            z.writestr(zi, buf.getvalue())
    os.replace(tmp, path)


def write_bundle(stem, frame=None, lanes=None, keys=None, meta=None):
    """Write `<stem>.npz` + `<stem>.json`.
      frame  IFACE132 frame record: {'components': {tag: [H, W, 3]}, 'events': {tag: class}, 'frame_xri': (9, H, W),
             'provenance': [...], optional 'note'}; float32 arrays.
      lanes  {name: (m, H, W) float32} 4 x 4 lattice guide lanes (names of rtlr3_r117._lane_names; optional diagnostics allowed);
      keys   (m, H, W) int32 surface keys (-1 = miss).
      meta   json-able dict: 'label', 'camera' (record), 'spp', 'sd', 'res' [W, H], 'nsub', 'revision' {geometry, source, transport,
             h2_state, optical, camera, resolution}, 'mapping', 'producer', 'guide_conventions', ...
    Returns the json path. Existing bundles are never overwritten."""
    stem = Path(stem)
    pj, pz = stem.with_suffix('.json'), stem.with_suffix('.npz')
    if pj.exists() or pz.exists():
        raise FileExistsError(f'bundle {stem} exists (bundles are never overwritten)')
    pj.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    fr_meta = None
    if frame is not None:
        comps = {k: np.asarray(_np(v), np.float32) for k, v in frame['components'].items()}
        for k, v in comps.items():
            arrays['comp__' + k] = v
        arrays['frame_xri'] = np.asarray(_np(frame['frame_xri']), np.float32)
        fr_meta = {'components': sorted(comps), 'events': {k: v for k, v in frame.get('events', {}).items()},
                   'xri_mapping': (None if frame.get('xri_mapping') is None else dict(frame['xri_mapping'])),
                   'ref_family': (None if frame.get('ref_family') is None else {k: list(v) for k, v in frame['ref_family'].items()}),
                   'provenance': frame.get('provenance', []), 'note': frame.get('note', '')}
    ln_meta = None
    if lanes is not None:
        for k, v in lanes.items():
            arrays['lane__' + k] = np.asarray(_np(v), np.float32)
        arrays['keys'] = np.asarray(_np(keys), np.int32)
        ln_meta = {'lanes': sorted(lanes), 'm': int(arrays['keys'].shape[0])}
    _write_npz_deterministic(pz, arrays)
    rec = {'schema': BUNDLE_SCHEMA, 'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'npz': {'file': pz.name, 'sha256': file_sha256(pz),
           'bytes': pz.stat().st_size}, 'arrays': {k: {'shape': list(v.shape), 'dtype': str(v.dtype), 'sha256': array_sha256(v)}
                                                   for k, v in sorted(arrays.items())},
           'frame': fr_meta, 'guides': ln_meta, 'meta': meta or {}}
    rec['record_sha256'] = hashlib.sha256(json.dumps(rec, sort_keys=True, default=str).encode()).hexdigest()
    tmp = Path(str(pj) + '.tmp')
    tmp.write_text(json.dumps(rec, indent=1, default=str), encoding='utf-8', newline='\n')
    os.replace(tmp, pj)
    return pj


def read_bundle(path):
    """Read and verify a bundle (json path or stem). Verifies: schema, record_sha256 of the json content, npz file sha256 and size,
    every array's dtype / shape / sha256, no extra or missing arrays. Raises BundleIntegrityError on any mismatch."""
    p = Path(path)
    pj = p if p.suffix == '.json' else p.with_suffix('.json')
    rec = json.loads(pj.read_text(encoding='utf-8'))
    if rec.get('schema') != BUNDLE_SCHEMA:
        raise BundleIntegrityError(f'{pj.name}: schema {rec.get("schema")!r} is not {BUNDLE_SCHEMA}')
    body = {k: v for k, v in rec.items() if k != 'record_sha256'}
    if hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest() != rec.get('record_sha256'):
        raise BundleIntegrityError(f'{pj.name}: json record sha256 mismatch (record edited)')
    pz = pj.parent / rec['npz']['file']
    if not pz.is_file() or pz.stat().st_size != rec['npz']['bytes'] or file_sha256(pz) != rec['npz']['sha256']:
        raise BundleIntegrityError(f'{pz.name}: npz file sha256 / size mismatch')
    with np.load(pz, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    if set(arrays) != set(rec['arrays']):
        raise BundleIntegrityError(f'{pz.name}: array set differs from the record')
    for k, v in arrays.items():
        e = rec['arrays'][k]
        if list(v.shape) != e['shape'] or str(v.dtype) != e['dtype'] or array_sha256(v) != e['sha256']:
            raise BundleIntegrityError(f'{pz.name}: array {k} does not match the record')
    out = {'record': rec, 'path': str(pj), 'frame': None, 'lanes': None, 'keys': None}
    if rec['frame'] is not None:
        out['frame'] = {'components': {k: arrays['comp__' + k] for k in rec['frame']['components']}, 'events': rec['frame']['events'],
                        'frame_xri': arrays['frame_xri'], 'provenance': rec['frame']['provenance'], 'note': rec['frame']['note']}
        if rec['frame'].get('xri_mapping') is not None:
            out['frame']['xri_mapping'] = rec['frame']['xri_mapping']
        if rec['frame'].get('ref_family') is not None:
            out['frame']['ref_family'] = rec['frame']['ref_family']
    if rec['guides'] is not None:
        out['lanes'] = {k: arrays['lane__' + k] for k in rec['guides']['lanes']}
        out['keys'] = arrays['keys']
    return out


XRI_SLOTS = ('E1', 'E2', 'HIGH')
# Parity alternatives of lr3_132.LR3Backend.frame: when several HIGH representations are evaluated together (parity runs), frame_xri
# uses HIGH_single + HIGH_tail and HIGH_native is an alternative representation of the same events (excluded from frame_xri).
PARITY_ALTERNATIVES = {'HIGH_native': ('HIGH_single',)}


def xri_slot_of(ev):
    """R0 event class -> XRI slot (plan 8.1; the same rule as optical_132.xri_mapping): 0 -> None (EMIT: added after reconstruction),
    1 -> 'E1', 2 -> 'E2' (optical LOW events included), >= 3 (exact count or '>=k', k >= 3) -> 'HIGH'. Anything else is refused."""
    s = str(ev).strip()
    ge = s.startswith('>=')
    n = int(s[2:] if ge else s)
    if ge:
        if n < 3:
            raise ValueError(f'event class {ev!r} does not determine an XRI slot')
        return 'HIGH'
    if n < 0:
        raise ValueError(f'event class {ev!r}')
    return {0: None, 1: 'E1', 2: 'E2'}.get(n, 'HIGH')


def xri_mapping_from_events(events, components=None):
    """tag -> slot ('E1' / 'E2' / 'HIGH' / None) for every tag of `events` (one shared mapping for producer checks and consumers).
    Parity alternatives (PARITY_ALTERNATIVES) map to None when one of their replacing tags is present in `components`."""
    mp = {tag: xri_slot_of(ev) for tag, ev in events.items()}
    present = set(components) if components is not None else set(events)
    for tag, repl in PARITY_ALTERNATIVES.items():
        if tag in mp and any(r in present for r in repl):
            mp[tag] = None
    return mp


def iface_frame_check(frame, tol=1e-6):
    """IFACE132 frame-record contract check usable on both stacks. Every slot of frame_xri = [E1, E2, HIGH] is compared with the sum
    of the tags that the shared mapping (xri_mapping_from_events, derived from 'events') assigns to it; closure of frame_xri against
    the sum of all mapped non-EMIT tags; the producer's declared 'xri_mapping' (if any) must equal the derived one. A slot is exact
    when it equals the float64 sum bitwise after float32 rounding of a single tag; with several tags (producer float32 sums in its own
    order) the slot rule is rel L1 <= tol. ok = every rule holds."""
    c = frame['components']
    ev = frame.get('events', {})
    out = {'has_EMIT_E1_E2': all(k in c for k in ('EMIT', 'E1', 'E2')), 'events_cover_components': set(ev) == set(c)}
    try:
        derived = xri_mapping_from_events(ev, c)
    except ValueError as e:
        out.update(mapping_error=str(e), ok=False)
        return out
    out['derived_mapping'] = derived
    declared = frame.get('xri_mapping')
    out['declared_mapping_present'] = declared is not None
    if declared is not None:
        out['declared_mapping_eq_derived'] = bool(dict(declared) == derived)
    fx = np.asarray(frame['frame_xri'], np.float64)
    hw = fx.shape[1:]
    oks = []
    for j, slot in enumerate(XRI_SLOTS):
        tags = sorted(k for k, v in derived.items() if v == slot)
        ref = np.zeros((3,) + hw)
        for k in tags:
            ref = ref + np.asarray(c[k], np.float64).transpose(2, 0, 1)
        got = fx[3 * j:3 * j + 3]
        exact = bool(np.array_equal(got, ref.astype(np.float32).astype(np.float64)))
        rel = float(np.abs(got - ref).sum() / max(np.abs(ref).sum(), 1e-300)) if np.abs(ref).sum() > 0 else float(np.abs(got).sum())
        out[f'{slot}_tags'] = tags
        out[f'{slot}_slot_exact'] = exact
        out[f'{slot}_slot_rel_l1'] = rel
        out[f'{slot}_slot_ok'] = bool(exact or rel <= tol)
        oks.append(out[f'{slot}_slot_ok'])
    mapped = [k for k, v in derived.items() if v is not None]
    tot = sum((np.asarray(c[k], np.float64).transpose(2, 0, 1) for k in mapped), np.zeros((3,) + hw))
    fsum = fx[0:3] + fx[3:6] + fx[6:9]
    out['closure_rel_l1_frame_xri_vs_mapped_tags'] = float(np.abs(fsum - tot).sum() / max(np.abs(tot).sum(), 1e-300))
    out['excluded_tags'] = sorted(k for k, v in derived.items() if v is None)
    out['ok'] = bool(out['has_EMIT_E1_E2'] and out['events_cover_components'] and all(oks)
                     and out['closure_rel_l1_frame_xri_vs_mapped_tags'] <= tol and out.get('declared_mapping_eq_derived', True))
    return out


# ======================================================================================================================= 2. new stack
_HEAVY_NAMES = ('LR3Renderer132', 'BundleRenderer132', 'ReconPipeline132', 'ResearchPipeline132', 'CrossBindingRequired', 'scene_of132',
                'Revision132', 'SLOT_FIELDS', 'raw_overhead', 'sensor_dict', 'release_runtime_reconstruction132', 'slot_key',
                'raw_overhead_campaign', 'scene_camera_record', 'RAW_LABELS')
_H = {}


def __getattr__(name):                       # PEP 562: the reconstruction stack is imported only when used (bundles stay light)
    if name in _HEAVY_NAMES:
        _init_heavy()
        return _H[name]
    raise AttributeError(name)


def _init_heavy():
    if _H:
        return _H
    os.environ.setdefault('RESTGI_RECON_STORE', STORE_DEFAULT)
    sys.path.insert(0, str(HERE))
    import lr3_132 as L132                   # env117 first: selects Mitsuba 3.9.1 (external/mi39_dyn101) before anything else
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sys.path.insert(0, str(EXP / 'ecro_recon_xri'))
    import recon_xri as XR                    # unchanged
    import pipe_r117 as PP                    # unchanged
    import rtlr3_r117 as RT                   # unchanged (guide_lanes / guide_post statements; module CKPT)
    import common_r117 as C17
    import recon_r115 as RU
    import recon_r116a as RX
    from collections import namedtuple
    C = L132.C
    P = L132.P
    E = L132.E
    mi, dr = L132.mi, L132.dr
    F, U, I32 = L132.F, L132.U, L132.I32
    DEV = L132.DEV
    NB = L132.NB

    Revision132 = namedtuple('Revision132', 'geometry source transport h2_state optical camera resolution')
    # plan 8.3: geometry-only guides key on (camera, geometry); edir on (camera, geometry, light, domain); R1' on the full tuple.
    # The camera RECORD is part of every cache key (pipe_r117.cam_key); 'camera' here is the renderer's camera model, 'resolution'
    # the output size (a resolution change can never return a guide of another size).
    SLOT_FIELDS = {('U',): ('geometry', 'camera', 'resolution'),
                   ('edir',): ('geometry', 'source', 'optical', 'camera', 'resolution'),
                   ('edir', 'R1'): Revision132._fields,
                   ('edir', 'R1D'): Revision132._fields}

    def slot_key(rev, slot):
        return tuple((f, getattr(rev, f)) for f in SLOT_FIELDS[tuple(slot)])

    class CrossBindingRequired(ValueError):
        """A U/G/T/D checkpoint was requested on a renderer whose transport is not the checkpoint's native snapshot and the pipeline
        was not constructed with cross_binding=True."""

    def sensor_dict(cam, res):
        """lr3_r115.sensor (camera record -> Mitsuba perspective sensor) as a load_dict dictionary (statements copied)."""
        W, H = res
        return {'type': 'perspective', 'fov': float(cam['fov_deg']), 'fov_axis': 'x',
                'to_world': mi.ScalarTransform4f().look_at(origin=cam['origin'], target=cam['target'], up=cam.get('up', [0, 1, 0])),
                'film': {'type': 'hdrfilm', 'width': int(W), 'height': int(H), 'rfilter': {'type': 'box'}},
                'sampler': {'type': 'independent', 'sample_count': 1}}

    def _dig(x):
        return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def _tsha(*ts):
        h = hashlib.sha256()
        for t in ts:
            if t is None:
                h.update(b'none'); continue
            a = t.detach().contiguous().cpu().numpy()
            h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
        return h.hexdigest()

    _FILE_SHA = {}

    def _ckpt_sha(path):
        k = str(path)
        if k not in _FILE_SHA:
            _FILE_SHA[k] = file_sha256(path)
        return _FILE_SHA[k]

    # Verified native tables (content binding). Populated ONLY by the adapter's own producers (set_native_from_runtime: the table of
    # an rtlr3_r117.Runtime, which loads rtlr3_r117.CKPT; set_scalar_h2_from_checkpoint: core132 ECROH2(SCALAR) computed here from
    # the checkpoint file). Key = content sha256 of the table(s); value = producer record incl. checkpoint sha256 and the source
    # (light) specification the table was computed for. A caller-provided table is 'native' only if its content is in this registry
    # for the current light specification; otherwise it is 'unverified' and needs cross_binding=True.
    _VERIFIED = {}

    def _cam_rev(cam):
        return 'unset' if cam is None else 'perspective-x_fov:' + _dig(PP.cam_key(cam))

    # ------------------------------------------------------------------------------------------------------------- LR3 renderer
    class LR3Renderer132:
        """Integrated LR3 renderer adapter. The frame is lr3_132.LR3Backend.frame (pt114a 'ecro' kmax-2 statements + EMIT + HIGH
        readout of the CURRENT transport state); one launch of spp samples (b = spp) with launch state sd (seed * 1000003, the XRI
        rule, or any uint64 state such as the WL118A replay splitmix rule); spp <= 64 as rtlr3_r117. Transport states carry the source revision they were computed for; a frame on a stale state is
        refused. Transport binding is content-bound:
          set_native_from_runtime(rt)            table of an rtlr3_r117.Runtime (loads rtlr3_r117.CKPT; stored WL114A relation;
                                                 SceneLights(64)); registered as verified -> kind 'native'
          set_scalar_h2_from_checkpoint(ckpt)    core132 ECROH2(SCALAR) tables computed HERE from the checkpoint file for the current
                                                 lights; registered as verified -> kind 'native'
          set_native_table(B) / set_scalar_h2(Bs, Bt)   caller-provided tables: 'native' only if their content sha256 is registered
                                                 (by the two producers above, in this process) for the current light specification,
                                                 otherwise kind 'unverified' (U / G / T need cross_binding=True)
          set_functional_h2(...)                 kind 'h2' (always cross_binding).
        Lights: only the scene's own emitters (SceneLights(m)); point / spot lights are refused because the edir guide samples the
        scene emitters (rtlr3_r117.guide_lanes), so a frame lit otherwise would carry an edir guide that does not describe its lighting."""
        ckpt_scene = 'lr3'

        def __init__(self, backend=None, res=(640, 360), lights=None, r1_impl=None):
            self.be = backend if backend is not None else L132.LR3Backend({'res': tuple(res)})
            self.res = tuple(res)
            self.set_lights(lights, _init=True)
            self._tr = None
            if r1_impl not in (None, 'native_table', 'functional'):
                raise ValueError(r1_impl)
            self.r1_impl = r1_impl                   # None = auto (native lane on native transport, R1' on H2); 'native_table' / 'functional'
            self.perm = None                         # D permutation (created lazily, released by release_reconstruction)
            self._dtab = None
            self._guides = {}                        # guide sensors per camera record (the eager analogue of rtlr3's guide programs)
            self.last = None
            self._last_cam = None
            self.n_guide_calls = 0

        # ---------------------------------------------------------------- state
        def set_lights(self, lights, _init=False):
            """SceneLights(m) (or None = SceneLights(64)) only: the source-encoding sample count m of the scene's own emitters
            (pt114a.SceneLights). Point / spot lights (P.Lights, dicts) are refused (edir guide contract, see the class doc)."""
            if not (lights is None or isinstance(lights, P.SceneLights)):
                raise ValueError('LR3Renderer132 accepts only the scene emitters (SceneLights(m)): the edir guide (rtlr3_r117.guide_lanes) '
                                 'samples the scene emitters, so point / spot lights would leave edir describing other lighting')
            spec = {'kind': 'scene', 'm': 64 if lights is None else int(lights.m)}
            self.light_spec = spec
            self.lights = P.SceneLights(spec['m'])
            self._src_rev = 'lights:' + _dig(spec)

        def _set(self, kind, frame_tables, functional, B_scalar, binding, producer, prov=None, source_rev=None, h2_state=None):
            b_single, tail, chart = functional
            self._tr = {'kind': kind, 'frame': frame_tables, 'b_single': b_single, 'tail': tail, 'chart': chart,
                        'B_scalar': B_scalar.float().contiguous(), 'binding': binding, 'producer': producer, 'prov': prov or [],
                        'source_rev': source_rev or self._src_rev,
                        'h2_state': h2_state or ('tables:' + _tsha(b_single, tail, B_scalar)[:16])}
            self._tr['B_scalar_d'] = E.t2d(self._tr['B_scalar'].reshape(-1))
            self._dtab = None

        def _verified(self, csha):
            """registry record if the content is verified for the CURRENT light specification, else None."""
            rec = _VERIFIED.get(csha)
            if rec is None or rec['source'] != self.light_spec:
                return None
            return rec

        def _install_native_B(self, B, csha, producer, ver):
            if ver is not None:
                binding = {'kind': 'native', 'name': ver['name'], 'ckpt_path': ver['ckpt_path'], 'ckpt_sha256_at_production': ver['ckpt_sha256'],
                           'content_sha256': csha, 'verified_by': ver['producer'], 'source': ver['source']}
            else:
                binding = {'kind': 'unverified', 'name': 'caller table (content not verified)', 'content_sha256': csha,
                           'source': self.light_spec}
            self._set(binding['kind'], {'B': B}, (B.view(B.shape[0], 1, NB, 1, 3), None, self.be.chart(C.SCALAR)), B, binding, producer,
                      h2_state='tables:' + csha[:16])

        def _install_scalar(self, Bs, Bt, csha, producer, ver):
            Bs, Bt = Bs.float().contiguous().clone(), Bt.float().contiguous().clone()
            Bsum = (Bs + Bt).contiguous()
            if ver is not None:
                binding = {'kind': 'native', 'name': ver['name'], 'ckpt_path': ver['ckpt_path'], 'ckpt_sha256_at_production': ver['ckpt_sha256'],
                           'content_sha256': csha, 'verified_by': ver['producer'], 'source': ver['source'],
                           'execution': 'core132 ECROH2(SCALAR) integrated path'}
            else:
                binding = {'kind': 'unverified', 'name': 'caller scalar tables (content not verified)', 'content_sha256': csha,
                           'source': self.light_spec}
            self._set(binding['kind'], {'B': Bsum}, (Bs.view(Bs.shape[0], 1, NB, 1, 3), Bt, self.be.chart(C.SCALAR)), Bsum, binding,
                      producer, h2_state='tables:' + csha[:16])

        def set_native_from_runtime(self, rt):
            """Install the CURRENT table of an rtlr3_r117.Runtime (group A's own B3 / gen117 table; the runtime loads rtlr3_r117.CKPT).
            The table is taken from the runtime (cloned), its content sha256 registered as verified for SceneLights(64). -> record."""
            if not isinstance(rt, RT.Runtime):
                raise TypeError('set_native_from_runtime needs an rtlr3_r117.Runtime')
            Lr = getattr(rt.lr, 'L', None)
            if type(Lr).__name__ != 'SceneLights' or int(getattr(Lr, 'm', -1)) != 64:
                raise ValueError('the rtlr3_r117 runtime table is not for SceneLights(64)')
            if self.light_spec != {'kind': 'scene', 'm': 64}:
                raise ValueError(f'renderer lights {self.light_spec} differ from the runtime table source (SceneLights(64))')
            ckpt = Path(RT.CKPT)
            B = rt.lr.B.detach().float().contiguous().clone()
            torch.cuda.synchronize()
            csha = _tsha(B)
            rec = {'producer': 'rtlr3_r117.Runtime (rt117_lr3 B3 + gen117 table, set_native_from_runtime)', 'name': 'VDEN_F_10202',
                   'ckpt_path': str(ckpt), 'ckpt_sha256': _ckpt_sha(ckpt), 'source': dict(self.light_spec), 'form': 'B',
                   'relation': 'rt117_lr3 init_state (stored WL114A relation) unless the runtime was updated', 'runtime_revision': list(rt.revision)}
            _VERIFIED[csha] = rec
            self._install_native_B(B, csha, rec['producer'], rec)
            return rec

        def set_native_from_groupA_record(self, npz_path, record):
            """Stage B harness (separate processes): install the table that an rtlr3_r117.Runtime produced in a SEPARATE group A
            process (xri_132 --groupAB-child A, which opens the historical renderer alone and writes its table B with the record).
            Verified before registration: the npz file sha256 and the array sha256 equal the record; the record's checkpoint sha256
            equals the checkpoint file's sha256 now (rtlr3_r117.CKPT); the record's source is SceneLights(64) = this renderer's lights.
            Registered as verified (producer recorded as the cross-process hand-off). -> record."""
            npz_path = Path(npz_path)
            if file_sha256(npz_path) != record['file_sha256']:
                raise BundleIntegrityError('group A table file sha256 differs from its record')
            with np.load(npz_path, allow_pickle=False) as z:
                Bn = np.ascontiguousarray(z['B'])
            if array_sha256(Bn) != record['array_sha256'] or Bn.dtype != np.float32 or Bn.ndim != 3:
                raise BundleIntegrityError('group A table array differs from its record')
            ckpt = Path(RT.CKPT)
            if _ckpt_sha(ckpt) != record['ckpt_sha256']:
                raise ValueError('group A table was produced from another checkpoint file')
            if record.get('source') != {'kind': 'scene', 'm': 64} or self.light_spec != {'kind': 'scene', 'm': 64}:
                raise ValueError('group A table / renderer lights are not SceneLights(64)')
            B = torch.as_tensor(Bn, device=DEV).float().contiguous()
            torch.cuda.synchronize()
            csha = _tsha(B)
            rec = {'producer': 'rtlr3_r117.Runtime in a separate group A process (xri_132 --groupAB-child A); table hand-off verified by '
                               'file / array sha256', 'name': 'VDEN_F_10202', 'ckpt_path': str(ckpt), 'ckpt_sha256': record['ckpt_sha256'],
                   'source': dict(self.light_spec), 'form': 'B', 'relation': 'rt117_lr3 init_state (stored WL114A relation)',
                   'groupA_record': {k: record[k] for k in ('file_sha256', 'array_sha256', 'pid') if k in record}}
            _VERIFIED[csha] = rec
            self._install_native_B(B, csha, rec['producer'], rec)
            return rec

        def set_scalar_h2_from_checkpoint(self, ckpt=None):
            """core132 ECROH2(SCALAR) tables computed by the adapter from the checkpoint FILE for the current lights (lr3_132
            load_native_model + geostate (stored relation) + relation(SCALAR) + source + integrated_scalar_tables); content registered
            as verified. -> (Bs, Bt, record)."""
            ckpt = Path(ckpt or L132.CKPT)
            sha = _ckpt_sha(ckpt)
            model = self.be.load_native_model(ckpt)
            gs = self.be.geostate(DEV)
            relS = self.be.relation(C.SCALAR, dev=DEV)
            s = self.be.source(self.lights, C.SCALAR)[0]
            Bs, Bt, _ = self.be.integrated_scalar_tables(model, gs, relS, s)
            Bs, Bt = Bs.float().contiguous(), Bt.float().contiguous()
            del model, gs, relS
            csha = _tsha(Bs, Bt)
            rec = {'producer': 'core132 ECROH2(SCALAR) + apply_h2 + bin_mean_tables (set_scalar_h2_from_checkpoint, adapter-internal)',
                   'name': 'VDEN_F_10202', 'ckpt_path': str(ckpt), 'ckpt_sha256': sha, 'source': dict(self.light_spec), 'form': 'Bs,Bt',
                   'relation': 'lr3_132.LR3Backend.relation(SCALAR) over the stored WL114A relation'}
            _VERIFIED[csha] = rec
            self._install_scalar(Bs, Bt, csha, rec['producer'], rec)
            return Bs, Bt, rec

        def set_native_table(self, B, producer):
            """Caller-provided scalar table B [N, 64, 3] (cloned). Kind 'native' only if its content sha256 was registered by a verified
            producer for the current lights; otherwise 'unverified' (cross_binding required)."""
            B = B.detach().float().contiguous().clone()
            torch.cuda.synchronize()
            csha = _tsha(B)
            self._install_native_B(B, csha, producer, self._verified(csha))
            return self._tr['binding']['kind']

        def set_scalar_h2(self, Bs, Bt, producer):
            """Caller-provided scalar split tables (frame table Bs + Bt; R1' = Bs (S = A = 1) + broadcast tail Bt). Same content rule as
            set_native_table."""
            csha = _tsha(Bs.detach().float().contiguous(), Bt.detach().float().contiguous())
            self._install_scalar(Bs.detach(), Bt.detach(), csha, producer, self._verified(csha))
            return self._tr['binding']['kind']

        def set_functional_h2(self, b_single, tail, chart, Bs, Bt, model_sha, producer, prov=None, source_rev=None):
            """Functional H2 transport: b_single [N, S, 64, A, 3] (single flight), tail [N, 64, 3] (broadcast Q/P), chart (core132.Chart).
            Frame HIGH = HIGH_single + HIGH_tail (lr3_132 functional readout); R1' default. B_scalar = Bs + Bt (bin-mean tables)."""
            self._set('h2', {'b_single': b_single, 'tail': tail, 'chart': chart}, (b_single, tail, chart), (Bs + Bt),
                      {'kind': 'h2', 'name': 'ECROH2', 'model_sha256': model_sha, 'basis': repr(chart.basis)}, producer, prov=prov,
                      source_rev=source_rev)

        def transport_binding(self):
            if self._tr is None:
                raise RuntimeError('no transport state')
            return dict(self._tr['binding'])

        def revision_at(self, cam):
            """Revision132 for a frame / guide of camera record `cam` (camera field = digest of pipe_r117.cam_key(cam); 'unset' for None)."""
            rv = self.be.revision()
            tr = self._tr or {}
            b = tr.get('binding', {})
            if b.get('kind') == 'native':
                tref = f"{b['name']}:{_ckpt_sha(b['ckpt_path'])[:16]}"
            elif b.get('kind') == 'h2':
                tref = f"ECROH2:{b['model_sha256'][:16]}"
            elif b.get('kind') == 'unverified':
                tref = f"unverified:{b['content_sha256'][:16]}"
            else:
                tref = None
            return Revision132(geometry=rv['geometry'][:16], source=self._src_rev, transport=tref, h2_state=tr.get('h2_state'),
                               optical='none (LR3: no optical domain)', camera=_cam_rev(cam), resolution=self.res)

        @property
        def revision(self):
            """revision of the last frame's camera (revision_at(cam) for an explicit camera)."""
            return self.revision_at(self._last_cam)

        def slot_revision(self, slot, cam=None):
            return slot_key(self.revision_at(cam), slot)

        def _check_state(self):
            if self._tr is None:
                raise RuntimeError('LR3Renderer132: no transport state (set_native_from_runtime / set_scalar_h2_from_checkpoint / ...)')
            if self._tr['source_rev'] != self._src_rev:
                raise RuntimeError('LR3Renderer132: transport state was computed for another light/source revision (stale)')

        # ---------------------------------------------------------------- frame
        def frame(self, cam, spp, sd, frozen=True, sens=None):
            """-> torch (9, H, W) float32 [E1, E2, HIGH] (means of ONE launch of spp samples); EMIT and the full IFACE132 record in
            self.last. sd: a uint64 launch state, seed * 1000003 (recon_xri.main_launch_state) or any other state (e.g. the WL118A
            replay rule common_r117.launch_seed_splitmix), as rtlr3_r117.Runtime.frame."""
            assert spp <= 64
            self._check_state()
            sd = int(sd)
            if not 0 <= sd < 2 ** 64:
                raise ValueError(f'launch state {sd} is not a uint64')
            if sens is not None:
                raise ValueError('LR3Renderer132 takes the camera record (or None = scene sensor), not a sensor object')
            camd = None if cam is None else sensor_dict(cam, self.res)
            # sd = seed * 1000003 (recon_xri.main_launch_state): the backend's seed rule (provenance records the seed); any other
            # uint64 (e.g. the WL118A replay rule common_r117.launch_seed_splitmix) is passed as the explicit state of the ONE
            # launch (lr3_132.LR3Backend.frame launch_state; identical statements: seed * 1000003 + 0 is that same state).
            kw = {'seed': sd // LAUNCH_MUL} if sd % LAUNCH_MUL == 0 else {'launch_state': sd}
            rec = self.be.frame(self.lights, self._tr['frame'], cam=camd, spp=spp, res=None if cam is not None else self.res, b=spp, **kw)
            self._last_cam = cam
            self.last = {'cam_key': None if cam is None else PP.cam_key(cam), 'spp': spp, 'sd': sd,
                         'launch_path': 'seed' if 'seed' in kw else 'launch_state',   # provenance: seed * 1000003 rule vs explicit uint64 state
                         'components': rec['components'],
                         'events': rec['events'], 'provenance': rec['provenance'] + [p.to_json() if hasattr(p, 'to_json') else p for p in self._tr['prov']],
                         'timing': rec['timing'], 'transport': self.transport_binding(), 'revision': self.revision_at(cam)._asdict()}
            return torch.from_numpy(np.ascontiguousarray(rec['frame_xri'])).to(DEV)

        def emit(self, like=None):
            """EMIT (3, H, W) of the last frame. Raises if the frame record has no EMIT component (never a silent zero)."""
            if self.last is None or 'EMIT' not in self.last['components']:
                raise KeyError('LR3Renderer132: the last frame record has no EMIT component')
            return torch.from_numpy(np.ascontiguousarray(self.last['components']['EMIT'].transpose(2, 0, 1))).to(DEV)

        # ---------------------------------------------------------------- guides
        def _sensor(self, cam):
            k = PP.cam_key(cam)
            s = self._guides.get(k)
            if s is None:
                if len(self._guides) >= 4:
                    self._guides.clear()
                s = self._guides[k] = mi.load_dict(sensor_dict(cam, self.res))
            return s

        def r1_mode(self):
            if self.r1_impl is not None:
                return self.r1_impl
            return 'functional' if self._tr['kind'] == 'h2' else 'native_table'      # native / unverified: scalar-table transports

        def _perm(self):
            if self.perm is None:
                self.perm = torch.as_tensor(C17.C6A.C6.shape_permutation(np.asarray(self.be.G.POBJ), C17.C6A.C6.CORRUPT_SEED), device=DEV)
            return self.perm

        def _native_table_d(self, corrupt):
            if not corrupt:
                return self._tr['B_scalar_d']
            if self._dtab is None:                    # rtlr3_r117.Runtime._corrupt statements on this transport's scalar table
                BD = self._tr['B_scalar'][self._perm()].contiguous()
                torch.cuda.synchronize()
                self._dtab = (BD, E.t2d(BD.reshape(-1)))
            return self._dtab[1]

        def _r1_lanes(self, sens):
            """The R1 lane statements of rtlr3_r117.guide_lanes (lattice ray, patch_of, front flip, front-facing mask, patch bin of -d),
            returning the per-lane evaluation point instead of the table lookup: fr, p (patch), bin, -d in the patch frame, x1."""
            ctx, scene = self.be.ctx, self.be.ctx.scene
            W, H = self.res
            nsub = 4
            n = W * H
            m = nsub * nsub
            lane = dr.arange(U, n * m)
            pix = lane % n
            sub = lane // n
            jx = (F(sub % nsub) + 0.5) / nsub
            jy = (F(sub // nsub) + 0.5) / nsub
            pos = mi.Point2f((F(pix % W) + jx) / W, (F(pix // W) + jy) / H)
            ray, _ = sens.sample_ray(0.0, 0.5, pos, mi.Point2f(0.5, 0.5))
            ray = mi.Ray3f(ray)
            si = scene.ray_intersect(ray, mi.Bool(True))
            ok = si.is_valid()
            d = ray.d
            sid = ctx.shape_id(si)
            pid, front = ctx.patch_of(si, sid, -d)
            okp = ok & (pid >= 0)
            si.n = dr.select(front, si.n, -si.n)
            si.sh_frame = mi.Frame3f(dr.select(front, si.sh_frame.n, -si.sh_frame.n))
            si.wi = si.to_local(-d)
            fr = okp & (si.wi.z > 1e-6)
            p = U(dr.maximum(pid, 0))
            lxyz = [dr.dot(-d, v) for v in ctx.patch_frame(p)]
            bn = ctx.bin_of(*lxyz)
            out = [dr.select(fr, F(1.), F(0.)), p, bn] + lxyz + [si.p.x, si.p.y, si.p.z]
            dr.eval(out)
            dr.sync_thread()
            t = [x.torch() for x in out]
            return {'fr': t[0] > 0.5, 'pid': t[1].long(), 'bn': t[2].long(), 'wl': torch.stack(t[3:6], 1).float(),
                    'x1': torch.stack(t[6:9], 1).double()}

        def eval_functional(self, pid, bn, wl, x1, pid_coef=None, chunk=1 << 18):
            """R1'(x1, -d) per lane (plan 8.2): sum_s h~_s(x1) sum_a g_a(tz, tp) b_single[q, s, bin, a] + tail[q, bin]; q = pid_coef (the
            row read: pid, or perm[pid] for R1D'), hats / within-bin coordinates of patch pid. -> [M, 3] float32."""
            tr = self._tr
            bsg, tail, chart = tr['b_single'], tr['tail'], tr['chart']
            basis = chart.basis
            q = pid if pid_coef is None else pid_coef
            M = pid.numel()
            out = torch.empty(M, 3, device=DEV, dtype=torch.float32)
            for a in range(0, M, chunk):
                sl = slice(a, min(M, a + chunk))
                hsp = L132.LR3Backend.raw_hats(chart, pid[sl], x1[sl]).float()
                w = wl[sl]
                tz, tp = L132.within_bin(w[:, 0], w[:, 1], w[:, 2], bn[sl])
                gang = basis.angular(tz, tp).float()
                v = torch.einsum('ms,ma,msac->mc', hsp, gang, bsg[q[sl], :, bn[sl]])
                if tail is not None:
                    v = v + tail[q[sl], bn[sl]]
                out[sl] = v
            return out

        def guides(self, cam, xnames=(), corrupt=False, frozen=True, impl='fused', sens=None, r1=None):
            """rtlr3_r117.Runtime.guides contract: keys / normal / depth / valid_frac / scf / alb / alb_std (+ descriptor fields 'x').
            Native lane statements (rtlr3_r117.guide_lanes, unchanged, eager on this renderer's scene); R1 = native lane on the
            transport's scalar table ('native_table') or R1' ('functional'); r1 overrides r1_mode() (qualification only)."""
            self._check_state()
            self.n_guide_calls += 1
            xnames = tuple(xnames)
            sens = sens if sens is not None else self._sensor(cam)
            want_r1 = any(x in ('R1', 'R1D') for x in xnames)
            mode = r1 or self.r1_mode()
            if want_r1 and mode == 'native_table':
                xn_dr, table = xnames, self._native_table_d(corrupt)
            else:
                xn_dr, table = tuple(x for x in xnames if x not in ('R1', 'R1D')), None
            lanes, key = RT.guide_lanes(self.be.ctx, self.be.ctx.scene, sens, self.res, 4, xn_dr, table)
            names = sorted(lanes)
            vals = [lanes[k] for k in names]
            dr.eval(vals, key)
            dr.sync_thread()
            W, H = self.res
            m = 16
            L = {k: v.torch().view(m, H, W) for k, v in zip(names, vals)}
            keys = key.torch().view(m, H, W).to(torch.int32).contiguous()
            if want_r1 and mode == 'functional':
                rl = self._r1_lanes(sens)
                pc = self._perm()[rl['pid']] if corrupt else None
                val = self.eval_functional(rl['pid'], rl['bn'], rl['wl'], rl['x1'], pid_coef=pc)
                fr = rl['fr']
                L['rw'] = fr.float().view(m, H, W)
                for c in range(3):
                    L[f'r{c}'] = torch.where(fr, val[:, c], torch.zeros_like(val[:, c])).view(m, H, W)
            return RT.guide_post(L, keys, self.res, m, xnames, impl)

        def release_reconstruction(self):
            """recon_xri.release_runtime_reconstruction analogue: guide sensors, D tables and the D permutation, Dr.Jit cache."""
            self._guides.clear()
            self._dtab = None
            self.perm = None
            dr.flush_malloc_cache()

        def resident_reconstruction(self):
            return {'guide_sensors': len(self._guides), 'D_table': self._dtab is not None, 'perm': self.perm is not None}

    # ------------------------------------------------------------------------------------------------------------- bundle renderer
    class BundleRenderer132:
        """Renderer adapter over a verified D01 state bundle (legacy-process frame + 4 x 4 lattice guide lanes). Labelled out-of-scene
        diagnostic: D01 has no scene-bound reconstruction checkpoint; ckpt_scene selects which scene's checkpoints are evaluated (always
        a cross binding). frame() returns the stored frame only for the stored camera record / spp / launch state."""

        def __init__(self, bundle, ckpt_scene='lr3'):
            self.b = read_bundle(bundle) if isinstance(bundle, (str, Path)) else bundle
            self.ckpt_scene = ckpt_scene
            if self.b['frame'] is not None:                  # IFACE132 contract of the stored frame (shared slot mapping) before use
                self.iface = iface_frame_check(self.b['frame'])
                if not self.iface['ok']:
                    raise BundleIntegrityError(f"bundle frame violates the IFACE132 [E1, E2, HIGH] mapping: "
                                               f"{ {k: v for k, v in self.iface.items() if k.endswith('_ok') or k.startswith('closure')} }")
            m = self.b['record']['meta']
            self.meta = m
            self.res = tuple(m['res'])
            self.cam = m['camera']
            self._guides = {}
            self.last = None
            self.n_guide_calls = 0

        def transport_binding(self):
            r = self.b['record']
            return {'kind': 'bundle_out_of_scene', 'scene': self.meta.get('scene', 'D01'), 'record_sha256': r['record_sha256'],
                    'npz_sha256': r['npz']['sha256'], 'transport': self.meta.get('revision', {}).get('transport'),
                    'label': self.meta.get('label')}

        def revision_at(self, cam=None):
            """the producer's revision record; the camera field is the digest of the bundle's camera record (the only camera)."""
            rv = self.meta.get('revision', {})
            r = Revision132(**{f: (tuple(rv[f]) if isinstance(rv.get(f), list) else rv.get(f)) for f in Revision132._fields})
            return r._replace(camera=f"{_cam_rev(self.cam)} | producer {r.camera}")

        @property
        def revision(self):
            return self.revision_at(None)

        def slot_revision(self, slot, cam=None):
            if cam is not None:
                self._match(cam)
            return slot_key(self.revision_at(cam), slot)

        def r1_mode(self):
            return 'bundle_lanes'

        def _match(self, cam):
            if PP.cam_key(cam) != PP.cam_key(self.cam):
                raise ValueError('BundleRenderer132: camera record differs from the bundle')

        def frame(self, cam, spp, sd, frozen=True, sens=None):
            self._match(cam)
            if int(spp) != int(self.meta['spp']) or int(sd) != int(self.meta['sd']):
                raise ValueError('BundleRenderer132: spp / launch state differ from the bundle')
            fr = self.b['frame']
            self.last = {'cam_key': PP.cam_key(cam), 'spp': spp, 'sd': sd, 'components': fr['components'], 'events': fr['events'],
                         'provenance': fr['provenance'], 'transport': self.transport_binding(), 'revision': self.revision._asdict()}
            return torch.from_numpy(np.ascontiguousarray(fr['frame_xri'])).to(DEV)

        def emit(self, like=None):
            """EMIT (3, H, W) of the stored frame. Raises if the bundle frame has no EMIT component (never a silent zero)."""
            if self.last is None or 'EMIT' not in self.last['components']:
                raise KeyError('BundleRenderer132: the bundle frame has no EMIT component')
            return torch.from_numpy(np.ascontiguousarray(self.last['components']['EMIT'].transpose(2, 0, 1))).to(DEV)

        def guides(self, cam, xnames=(), corrupt=False, frozen=True, impl='fused', sens=None):
            self._match(cam)
            self.n_guide_calls += 1
            xnames = tuple(xnames)
            if corrupt:
                raise ValueError('BundleRenderer132: D (deranged R1) is not defined for bundles')
            Ls = self.b['lanes']
            if any(x in ('R1', 'R1D') for x in xnames) and not all(k in Ls for k in LANE_NAMES_R1):
                raise ValueError("BundleRenderer132: the bundle carries no R1' lanes (T is unsupported for this bundle)")
            if 'edir' in xnames and not all(k in Ls for k in LANE_NAMES_EDIR):
                raise ValueError('BundleRenderer132: the bundle carries no edir lanes')
            need = list(LANE_NAMES_BASE) + (list(LANE_NAMES_EDIR) if 'edir' in xnames else []) + \
                (list(LANE_NAMES_R1) if any(x in ('R1', 'R1D') for x in xnames) else [])
            m = self.b['keys'].shape[0]
            L = {k: torch.from_numpy(np.ascontiguousarray(Ls[k])).to(DEV) for k in need}
            keys = torch.from_numpy(np.ascontiguousarray(self.b['keys'])).to(DEV).contiguous()
            return RT.guide_post(L, keys, self.res, m, xnames, impl)

        def release_reconstruction(self):
            self._guides.clear()

        def resident_reconstruction(self):
            return {'guide_sensors': 0, 'D_table': False, 'perm': False}

    ADAPTERS132 = (LR3Renderer132, BundleRenderer132)

    def scene_of132(renderer):
        """Explicit adapter registry: the WL132 adapters (checkpoint scene from the adapter: 'lr3' for LR3Renderer132, chosen
        explicitly for a bundle) plus the historical adapters through recon_xri.scene_of unchanged; anything else is refused."""
        if isinstance(renderer, ADAPTERS132):
            s = renderer.ckpt_scene
            if s not in ('lr3', 'sss'):
                raise ValueError(f'unknown checkpoint scene {s!r}')
            return s
        return XR.scene_of(renderer)

    def release_runtime_reconstruction132(renderer):
        if isinstance(renderer, ADAPTERS132):
            renderer.release_reconstruction()
        else:
            XR.release_runtime_reconstruction(renderer)

    # ------------------------------------------------------------------------------------------------------------- pipelines
    class _Pipeline132(XR._XRIPipeline):
        """recon_xri._XRIPipeline with the WL132 adapter registry, per-slot guide revisions (plan 8.3) and the renderer-transport
        binding check. cross_binding=True must be given explicitly to run U/G/T/D on a transport that is not the checkpoints'
        native snapshot (H2, optical, bundles); the decision is recorded in every render132 output as checkpoint transferability."""

        def __init__(self, renderer, scene=None, store=None, cross_binding=False):
            s = scene_of132(renderer)
            if scene is not None and scene != s:
                raise ValueError(f'scene {scene!r} does not match the renderer ({s!r})')
            PP.Pipeline.__init__(self, renderer, s)
            self.store = store if store is not None else XR.default_store()
            self._tok = XR._token(renderer)
            self.cross_binding = bool(cross_binding)
            self.binding, self._bkey = None, None

        def _is132(self):
            return isinstance(self.r, ADAPTERS132)

        def check_binding132(self):
            if not self._is132():
                self.store.check_binding(self.scene, self.r)
                self.binding = {'status': 'historical_adapter_native_snapshot'}
                return self.binding
            tb = self.r.transport_binding()
            key = json.dumps(tb, sort_keys=True, default=str)
            if key == self._bkey:
                return self.binding
            q = self.store.m['transport_bindings'][self.scene]['qualified']
            if tb['kind'] == 'native':
                # content binding: the installed table's content sha256 must be registered by a verified producer (adapter-internal)
                # for the renderer's current lights, from a checkpoint file whose sha256 is the manifest's qualified binding.
                ver = _VERIFIED.get(tb.get('content_sha256'))
                if ver is None or ver['source'] != tb.get('source') or ver['source'] != getattr(self.r, 'light_spec', None):
                    raise ValueError(f"{self.scene}: native transport content {str(tb.get('content_sha256'))[:16]} is not a verified table "
                                     "for the current lights")
                if tb['name'] != q['name']:
                    raise ValueError(f"{self.scene}: native snapshot {tb['name']} is not the qualified binding {q['name']}")
                if ver['ckpt_sha256'] != q['sha256'] or _ckpt_sha(tb['ckpt_path']) != q['sha256']:
                    raise ValueError(f"{self.scene}: native checkpoint {tb['ckpt_path']} does not match the qualified binding sha256")
                tr = self.r._tr
                now_sha = _tsha(tr['B_scalar']) if ver['form'] == 'B' else \
                    _tsha(tr['b_single'].reshape(tr['b_single'].shape[0], NB, 3), tr['tail'])
                if now_sha != tb['content_sha256']:
                    raise ValueError(f'{self.scene}: installed native table content differs from its verified sha256')
                rec = {'status': 'same_snapshot', 'label': 'native snapshot binding verified by table content (same-input regime)',
                       'qualified': q['name'], 'content_sha256': tb['content_sha256'], 'verified_by': ver['producer'],
                       'cross_binding_flag': self.cross_binding, 'renderer_transport': tb}
            else:
                if not self.cross_binding:
                    raise CrossBindingRequired(f"{self.scene} reconstruction checkpoints are bound to {q['name']}; the renderer transport is "
                                               f"{tb['kind']} ({tb.get('name')}). Construct the pipeline with cross_binding=True to run a "
                                               "labelled checkpoint-transferability evaluation.")
                rec = {'status': 'cross_binding', 'label': 'checkpoint transferability (new domain)', 'qualified_binding': q,
                       'renderer_transport': tb, 'cross_binding_flag': True,
                       'note': 'not a same-input equivalence; checkpoints were trained on the native snapshot'}
            self.binding, self._bkey = rec, key
            return rec

        def _net(self, arm, k):
            name = XR.ckpt_name(self.scene, arm, k)
            if name not in self.nets:
                self.store.require(self.scene, arm, k, self.ROLES)
                self.check_binding132()
                p = self.store.path(name)
                net = RU.load_am(p) if arm == 'U' else XR.R6.load_t(p)
                self.store.check_params(name, net)
                self.nets[name] = net
            return name, self.nets[name]

        def _validate(self, mode, k):
            if mode not in self.MODES:
                raise ValueError(f'mode {mode!r} is not available here ({self.MODES}); D is a research-only control (ResearchPipeline132)')
            if mode != 'RAW':
                self.store.require(self.scene, mode, k, self.ROLES)
                self.check_binding132()
                self.store.path(XR.ckpt_name(self.scene, mode, k))

        def set_renderer(self, renderer):
            s = scene_of132(renderer)
            if s != self.scene:
                raise ValueError(f'renderer scene {s!r} does not match the pipeline ({self.scene!r}); checkpoints are per scene')
            PP.Pipeline.set_renderer(self, renderer)
            self._tok = XR._token(renderer)
            self.binding, self._bkey = None, None

        def guides(self, cam, mode):
            tok = XR._token(self.r)
            if tok != self._tok:
                if scene_of132(self.r) != self.scene:
                    raise ValueError('renderer scene changed without set_renderer')
                self.cache.clear()
                self._tok = tok
                self.binding, self._bkey = None, None
            if not self._is132():
                return PP.Pipeline.guides(self, cam, mode)
            xn = PP.XN[mode]
            slot = ('U',) if len(xn) == 0 else xn
            r1tag = ('r1_mode', self.r.r1_mode()) if any(x in ('R1', 'R1D') for x in xn) else ('r1_mode', None)
            key = (PP.cam_key(cam), self.r.slot_revision(slot, cam), r1tag)
            hit = self.cache.get(slot)
            if hit is not None and hit[0] == key:
                self.stats['guide_hits'] += 1
                return hit[1]
            self.stats['guide_misses'] += 1
            g = self.r.guides(cam, xn if mode != 'D' else ('edir', 'R1'), corrupt=(mode == 'D'))
            self.cache[slot] = (key, g)
            return g

        def render(self, cam, spp, sd):
            """pipe_r117.Pipeline.render contract: -> (LOW, HIGH) only (the XRI public path; EMIT is NOT part of this return). Use
            render132 for the WL132 composition with EMIT."""
            if self.mode != 'RAW':
                self.check_binding132()          # every non-RAW frame: a transport change after activation is never silently reused
            return PP.Pipeline.render(self, cam, spp, sd)

        def render132(self, cam, spp, sd):
            """-> dict LOW / HIGH (reconstructed, or native in RAW), EMIT (never reconstructed, added after reconstruction), TOTAL =
            LOW + HIGH + EMIT, mode, binding record, R1 implementation (T / D), ownership mapping and revision. LOW / HIGH alias the
            graph buffers in non-RAW modes (valid until the next render in that mode); EMIT / TOTAL are new tensors. A WL132 adapter
            whose frame has no EMIT raises; a historical adapter has no EMIT component (EMIT None, TOTAL = LOW + HIGH, labelled)."""
            lo, hi = self.render(cam, spp, sd)
            if self._is132():
                em, est = self.r.emit(like=lo), 'frame EMIT component (events 0)'
                tot = lo + hi + em
            else:
                em, est = None, 'not computed by the historical adapter (no EMIT component)'
                tot = lo + hi
            xn = PP.XN.get(self.mode) or ()
            r1 = self.r.r1_mode() if (self._is132() and any(x in ('R1', 'R1D') for x in xn)) else None
            return {'LOW': lo, 'HIGH': hi, 'EMIT': em, 'EMIT_status': est, 'TOTAL': tot, 'mode': self.mode, 'k': int(self.k),
                    'binding': self.binding if self.mode != 'RAW' else {'status': 'RAW (no checkpoint read)'}, 'r1_mode': r1,
                    'mapping': {'LOW': 'events 1-2 (E1 + E2 slots)', 'HIGH': 'events >= 3', 'EMIT': 'events 0: added after reconstruction, never reconstructed'},
                    'revision': self.r.revision_at(cam)._asdict() if self._is132() else list(self.r.revision)}

        def release(self):
            PP.Pipeline.release(self)
            release_runtime_reconstruction132(self.r)
            self.mode, self.k = 'RAW', 0
            self.binding, self._bkey = None, None
            import gc
            gc.collect()
            torch.cuda.synchronize()
            clear = getattr(torch._C, '_cuda_clearCublasWorkspaces', None)
            if clear is not None:
                clear()
            torch.cuda.empty_cache()

    class ReconPipeline132(_Pipeline132, XR.ReconPipeline):
        """Ordinary single-mode pipeline (RAW | U | G | T), recon_xri.ReconPipeline eviction / refusals inherited unchanged."""

    class ResearchPipeline132(_Pipeline132, XR.ResearchPipeline):
        """Research tooling (adds D on R1D / R1D', paired reconstruct, multi-residency), recon_xri.ResearchPipeline inherited."""

    # ------------------------------------------------------------------------------------------------------------- RAW overhead
    RAW_LABELS = ('A0', 'A1', 'Q', 'I', 'B')

    def scene_camera_record(rtA):
        """v_rawqc_xri.py statements: the LR3 scene camera as a camera record (traverse of Main's own scene sensor)."""
        sens0 = rtA.lr.scene.sensors()[0]
        p = mi.traverse(sens0)
        M = np.array(p['to_world'].matrix, dtype=np.float64).reshape(4, 4)
        o = M[:3, 3]
        return sens0, {'origin': [float(x) for x in o], 'target': [float(x) for x in o + M[:3, 2]], 'up': [float(x) for x in M[:3, 1]],
                       'fov_deg': float(np.asarray(p['x_fov']).ravel()[0])}

    def raw_overhead(rtA, rB, n_warm, n_meas, seed_si=1, gate=True, rules_seed=None, log=None):
        """WL118A RAW-overhead method (ecro_recon_xri/validation/v_rawqc_xri.py statements; rules_xri.block_bootstrap /
        amendment_decision), extended by one label for the integrated adapter frame. Labels per block (one synchronized complete call
        each, same launch state):
          A0, A1  Main's own native frame (identical work): rtA.lr.frame(rtA.lr.Bd, 1, s) on the scene sensor (rt117_lr3, frozen)
          Q       the historical public RAW path: recon_xri.ReconPipeline(rtA).render(cam, 1, main_launch_state(s)) (WL118A's B)
          I       the integrated adapter frame alone (no pipeline): rB.frame(cam, 1, s * 1000003) (LR3Renderer132, eager)
          B       the WL132 public RAW path: ReconPipeline132(rB).render(cam, 1, main_launch_state(s)), default mode RAW
        cam = the LR3 scene camera record (v_rawqc_xri). With 5 labels every one of the 120 label orders occurs exactly once per 120
        measured blocks (shuffled with a fixed generator; the WL118A design had 4 labels x 24 orders x 5). Untimed checks before / after
        (B == I and B == Q bitwise; public vs native frame rule; program vs native bitwise; RAW holds nothing / manifest unread);
        exclusivity gate (timing_r117.wait_exclusive) before when gate=True, exclusivity (timing_r114.exclusive) and recording counts
        before / after; validity block. Ratios: A1/A0 (A/A noise), B/A0 (contract statistic: integrated public RAW vs historical native),
        Q/A0, I/A0 (integrated frame slowdown), B/I (pipeline overhead over the adapter frame), B/Q."""
        import itertools
        import random
        for d_ in (EXP / 'ecro_recon_xri' / 'validation', EXP / 'ecro_rep114', EXP / 'ecro_rep117'):
            if str(d_) not in sys.path:
                sys.path.insert(0, str(d_))
        import common_xri as CXv
        import rules_xri as RLX
        import timing_r117 as TM
        import timing_r114 as T4
        if tuple(rB.res) != tuple(rtA.res):
            raise ValueError('rtA and rB must have the same resolution')
        if rB.transport_binding()['kind'] != 'native':
            raise ValueError('raw_overhead: rB must carry the verified native table')
        si = 1 if seed_si is None else int(seed_si)
        rules_seed = CXv.seed(3, si, 993) if rules_seed is None else rules_seed
        out = {'labels': RAW_LABELS, 'n_warm': n_warm, 'n_meas': n_meas, 'design': 'WL118A v_rawqc_xri + label I (integrated adapter frame)',
               'seed_rule': 'common_xri.seed(3, si, block)', 'si': si}
        out['gate'] = TM.wait_exclusive(6 * 3600) if gate else {'skipped': 'smoke (no exclusivity gate)'}
        t_start = time.perf_counter()
        lr = rtA.lr
        W, H = rtA.res
        sens0, cam = scene_camera_record(rtA)
        out['camera'] = cam
        plQ = XR.ReconPipeline(rtA, store=XR.CheckpointStore())
        plB = ReconPipeline132(rB, store=XR.CheckpointStore())

        def native(s):
            return lr.frame(lr.Bd, 1, s)

        def native9(s):
            return lr.frame(lr.Bd, 1, s)[1].view(9, H, W)

        def Q(s):
            return plQ.render(cam, 1, XR.main_launch_state(s))

        def I_(s):
            return rB.frame(cam, 1, s * LAUNCH_MUL)

        def B(s):
            return plB.render(cam, 1, XR.main_launch_state(s))
        fns = {'A0': native, 'A1': native, 'Q': Q, 'I': I_, 'B': B}

        def recordings():
            return {'native': {str(k): getattr(f, 'n_recordings', None) for k, f in lr._frames.items()},
                    'historical_adapter': {str(k): getattr(f, 'n_recordings', None) for k, f in rtA._frames.items()},
                    'integrated': 'eager frame (no frozen program)'}

        def checks(s):
            b, q = B(s), Q(s)
            i9 = I_(s).clone()
            nat = native9(s)
            ck = {'B_eq_I_bitwise': bool(torch.equal(b[0], i9[0:3] + i9[3:6]) and torch.equal(b[1], i9[6:9])),
                  'B_eq_Q_bitwise': bool(torch.equal(b[0], q[0]) and torch.equal(b[1], q[1])),
                  'public_Q_vs_native': CXv.stat(torch.cat([q[0], q[1]]), torch.cat([nat[0:3] + nat[3:6], nat[6:9]])),
                  'public_B_vs_native': CXv.stat(torch.cat([b[0], b[1]]), torch.cat([nat[0:3] + nat[3:6], nat[6:9]])),
                  'program_vs_native_bitwise': bool(torch.equal(rtA.frame(None, 1, s * LAUNCH_MUL, sens=sens0), nat))}
            ck['public_Q_vs_native_frame_rule'] = RLX.frame_ok(ck['public_Q_vs_native'])
            ck['public_B_vs_native_frame_rule'] = RLX.frame_ok(ck['public_B_vs_native'])
            empty = {'nets': [], 'graphs': [], 'cache_slots': []}
            ck['raw_holds_nothing'] = bool(plB.resident() == empty and plB.store._m is None and plQ.resident() == empty and plQ.store._m is None
                                           and rB.n_guide_calls == n_guides0)
            ck['ok'] = bool(ck['B_eq_I_bitwise'] and ck['B_eq_Q_bitwise'] and ck['public_B_vs_native_frame_rule']
                            and ck['public_Q_vs_native_frame_rule'] and ck['program_vs_native_bitwise'] and ck['raw_holds_nothing'])
            return ck
        n_guides0 = rB.n_guide_calls
        out['checks_before'] = checks(CXv.seed(3, si, 990))
        out['recordings_after_checks'] = recordings()
        perms = list(itertools.permutations(RAW_LABELS))
        rng = random.Random(CXv.seed(3, si, 991))
        warm = [perms[i % len(perms)] for i in range(n_warm)]
        rng.shuffle(warm)
        measured = [perms[i % len(perms)] for i in range(n_meas)]
        rng.shuffle(measured)
        order = warm + measured

        def timed(fn, s):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn(s)
            torch.cuda.synchronize()
            return 1e3 * (time.perf_counter() - t0)
        torch.cuda.synchronize()
        out['excl_before'] = T4.exclusive()
        out['smi_before'] = TM.smi()
        blocks = []
        out['recordings_after_warm_up'] = recordings()
        for b, perm in enumerate(order):
            s = CXv.seed(3, si, b)
            rec = {'block': b, 'phase': 'warm' if b < n_warm else 'measured', 'order': list(perm), 'seed': s}
            for lab in perm:
                rec[lab] = timed(fns[lab], s)
            blocks.append(rec)
            if b == n_warm - 1:
                out['recordings_after_warm_up'] = recordings()
            if log is not None and (b + 1) % 24 == 0:
                log('raw_overhead block', b + 1, '/', len(order))
        out['recordings_after_measured'] = recordings()
        out['smi_after'] = TM.smi()
        out['excl_after'] = T4.exclusive()
        out['checks_after'] = checks(CXv.seed(3, si, 992))
        out['blocks'] = blocks
        out['seconds'] = time.perf_counter() - t_start
        mb = [r for r in blocks if r['phase'] == 'measured']
        X = {lab: np.array([r[lab] for r in mb]) for lab in RAW_LABELS}
        out['median_ms'] = {lab: float(np.median(v)) for lab, v in X.items()}
        out['orders_balanced'] = bool(n_meas % len(perms) == 0)
        out['ratios'] = {'A1/A0': RLX.block_bootstrap(X, 'A1', 'A0', rules_seed), 'B/A0': RLX.block_bootstrap(X, 'B', 'A0', rules_seed),
                         'Q/A0': RLX.block_bootstrap(X, 'Q', 'A0', rules_seed), 'I/A0': RLX.block_bootstrap(X, 'I', 'A0', rules_seed),
                         'B/I': RLX.block_bootstrap(X, 'B', 'I', rules_seed), 'B/Q': RLX.block_bootstrap(X, 'B', 'Q', rules_seed)}
        out['validity'] = {'gate_passed_or_skipped': not out['gate'].get('timeout', False),
                           'exclusive_before': bool(out['excl_before']['ok']), 'exclusive_after': bool(out['excl_after']['ok']),
                           'checks_before_ok': out['checks_before']['ok'], 'checks_after_ok': out['checks_after']['ok'],
                           'no_recording_during_measured': out['recordings_after_warm_up'] == out['recordings_after_measured'],
                           'orders_balanced': out['orders_balanced']}
        out['valid'] = all(out['validity'].values())
        out['decision_B_over_A0_1p05'] = RLX.amendment_decision(out['ratios']['A1/A0'], out['ratios']['B/A0'], out['valid'])
        return out

    def raw_overhead_campaign(out_json, n_warm=12, n_meas=120, gate=True, res=(640, 360)):
        """the full measurement as one process (NOT run by the work package): group A runtime + integrated renderer with the
        verified native table, raw_overhead, JSON with provenance."""
        rtA = XR.open_renderer('lr3', res=res)
        rB = LR3Renderer132(L132.LR3Backend({'res': tuple(res)}), res)
        rB.set_native_from_runtime(rtA)
        out = raw_overhead(rtA, rB, n_warm, n_meas, gate=gate, log=lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True))
        out['note'] = ('full WL118A-method measurement' if (gate and n_meas >= 120) else
                       f'NOT a decision run ({n_warm} + {n_meas} blocks, gate {gate})')
        out['code_sha256'] = {k: file_sha256(p) for k, p in {'xri_132': HERE / 'xri_132.py', 'lr3_132': HERE / 'lr3_132.py',
                                                              'recon_xri': EXP / 'ecro_recon_xri' / 'recon_xri.py'}.items()}
        out['versions'] = L132.E.versions()
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(out, indent=1, default=_jd), encoding='utf-8', newline='\n')
        return out

    _H.update(LR3Renderer132=LR3Renderer132, BundleRenderer132=BundleRenderer132, ReconPipeline132=ReconPipeline132,
              ResearchPipeline132=ResearchPipeline132, CrossBindingRequired=CrossBindingRequired, scene_of132=scene_of132,
              Revision132=Revision132, SLOT_FIELDS=SLOT_FIELDS, raw_overhead=raw_overhead, sensor_dict=sensor_dict,
              raw_overhead_campaign=raw_overhead_campaign, scene_camera_record=scene_camera_record, RAW_LABELS=RAW_LABELS, _VERIFIED=_VERIFIED,
              release_runtime_reconstruction132=release_runtime_reconstruction132, slot_key=slot_key,
              _mods={'L132': L132, 'XR': XR, 'PP': PP, 'RT': RT, 'RU': RU, 'RX': RX, 'C17': C17, 'torch': torch, 'C': C, 'P': P, 'E': E,
                     'mi': mi, 'dr': dr})
    return _H


# ======================================================================================================================= selftest
def _jd(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (set, tuple)):
        return list(x)
    return str(x)


def selftest(out_json, phases, d01_bundle=None, raw_blocks=6, mem_gb=4.0):
    H = _init_heavy()
    M = H['_mods']
    L132, XR, PP, RT, RU, RX, torch, C, P = (M[k] for k in ('L132', 'XR', 'PP', 'RT', 'RU', 'RX', 'torch', 'C', 'P'))
    dr = M['dr']
    sys.path.insert(0, str(EXP / 'ecro_recon_xri' / 'validation'))
    import common_xri as CX
    DEV = L132.DEV
    torch.cuda.set_per_process_memory_fraction(min(1.0, mem_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    prev = json.loads(out_json.read_text(encoding='utf-8')) if out_json.exists() else {}
    res = {'date': time.strftime('%Y-%m-%d %H:%M:%S'), 'phases': sorted(phases), 'versions': L132.E.versions(),
           'code_sha256': {k: L132.C.sha256_file(p) for k, p in {
               'xri_132': HERE / 'xri_132.py', 'lr3_132': HERE / 'lr3_132.py', 'core132': HERE / 'core132.py',
               'recon_xri': EXP / 'ecro_recon_xri' / 'recon_xri.py', 'pipe_r117': EXP / 'ecro_rep117' / 'pipe_r117.py',
               'rtlr3_r117': EXP / 'ecro_rep117' / 'rtlr3_r117.py'}.items()},
           'store': os.environ.get('RESTGI_RECON_STORE'), 'checks': {}, 'info': {}}
    res['torch_memory_cap_gib'] = mem_gb
    res['pytorch_cuda_alloc_conf'] = os.environ.get('PYTORCH_CUDA_ALLOC_CONF')
    CK = res['checks']
    # in-process group A vs B smoke (NOT evidence; same-process call-history dependence): recorded, never gating all_checks_pass
    INP = res['inproc_smoke_checks'] = {}
    part = '+'.join(sorted(phases))
    merged = prev if prev.get('schema') == 'xri_132_selftest' else {'schema': 'xri_132_selftest', 'parts': {}, 'checks': {}}

    def save_merged():
        merged['parts'][part] = {k: v for k, v in res.items() if k not in ('checks', 'inproc_smoke_checks')}
        merged['checks'].update(CK)
        merged.setdefault('inproc_smoke_checks', {}).update(INP)
        merged['inproc_smoke_all_true'] = all(bool(v) for v in merged['inproc_smoke_checks'].values())
        merged['inproc_smoke_label'] = ('NON-GATING: in-process group A (rtlr3_r117) vs group B comparisons; both renderers open in one '
                                        'process, where E1 / E2 depend on call history. Evidence = xri_132.py --stageB-groupAB')
        merged['all_checks_pass'] = all(bool(v) for v in merged['checks'].values())
        merged['n_checks'] = len(merged['checks'])
        merged['date'] = time.strftime('%Y-%m-%d %H:%M:%S')
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(merged, indent=1, default=_jd), encoding='utf-8', newline='\n')

    def save():
        save_merged()

    def log(*a):
        print(time.strftime('%H:%M:%S'), *a, flush=True)

    def devmem():
        f, t = torch.cuda.mem_get_info()
        return {'device_used_mib': (t - f) / 2 ** 20, 'torch_alloc_mib': torch.cuda.memory_allocated() / 2 ** 20,
                'torch_max_alloc_mib': torch.cuda.max_memory_allocated() / 2 ** 20, 'torch_reserved_mib': torch.cuda.memory_reserved() / 2 ** 20}
    res['info']['mem_start'] = devmem()

    def same(a, b):
        return bool(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))

    def cl(o):
        return o[0].clone(), o[1].clone()

    def lohi(c):
        return c[0:3] + c[3:6], c[6:9]

    def gcmp(gA, gB):
        a, b = CX.gflat(gA), CX.gflat(gB)
        out = {'names_equal': sorted(a) == sorted(b)}
        for k in sorted(set(a) & set(b)):
            if k == 'keys':
                ka, kb = a[k], b[k]
                ma, mb = ka >= 0, kb >= 0
                pairs = np.unique(np.stack([ka[ma & mb], kb[ma & mb]], 1), axis=0) if (ma & mb).any() else np.zeros((0, 2))
                bij = bool(np.array_equal(ma, mb) and len(np.unique(pairs[:, 0])) == len(pairs) == len(np.unique(pairs[:, 1])))
                out['keys'] = {'bitwise': bool(np.array_equal(ka, kb)), 'miss_mask_equal': bool(np.array_equal(ma, mb)),
                               'bijective_relabel': bij, 'n_ids': int(len(pairs))}
            else:
                out[k] = bool(np.array_equal(a[k], b[k]))
        out['all_non_key_bitwise'] = all(v for k, v in out.items() if k not in ('keys', 'names_equal')) and out['names_equal']
        return out

    V = json.loads((EXP / 'ecro_rep116' / 'views' / 'lr3_116.json').read_text(encoding='utf-8'))['views']
    camA, camB = V['LD00']['cam'], V['LD01']['cam']
    sdA = XR.main_launch_state(1320801)
    sdB = XR.main_launch_state(1320802)

    loads = []
    _torch_load = torch.load

    def counting_load(*a, **k):
        loads.append(str(a[0]) if a else str(k.get('f')))
        return _torch_load(*a, **k)
    torch.load = counting_load

    be = L132.LR3Backend({'res': (640, 360)})
    rB = H['LR3Renderer132'](be, (640, 360))
    res['info']['backend'] = {'N': be.N, 'geo_identity': be.geo_identity}

    # ========================================================================================== phase A: group A vs group B
    rtA = None
    if 'A' in phases or 'L' in phases or 'Q1' in phases:
        rtA = XR.open_renderer('lr3', res=(640, 360))
        B_nat = rtA.lr.B.detach().clone()
        res['info']['native_table_verification'] = rB.set_native_from_runtime(rtA)
        res['info']['mem_after_group_A_runtime'] = devmem()
        res['info']['native_table_sha256'] = rB.transport_binding()['content_sha256']
    if 'A' in phases:
        t0 = time.perf_counter()
        A = {}
        plA = XR.ReconPipeline(rtA)
        plB = H['ReconPipeline132'](rB)
        A['default_mode_RAW'] = (plA.mode == 'RAW' and plB.mode == 'RAW')
        for spp in (1, 4):
            for sd in (sdA, sdB):
                fa = rtA.frame(camA, spp, sd).clone()
                fb = rB.frame(camA, spp, sd)
                la, lb = cl(plA.render(camA, spp, sd)), cl(plB.render(camA, spp, sd))
                r132 = plB.render132(camA, spp, sd)
                A[f'raw_spp{spp}_sd{sd}'] = {'frame9_A_vs_B': CX.stat(fb, fa), 'public_RAW_A_vs_B_bitwise': same(la, lb),
                                             'EMIT_sum': float(r132['EMIT'].sum()), 'EMIT_nonzero_px': int((r132['EMIT'].sum(0) > 0).sum()),
                                             'TOTAL_eq_LOW_HIGH_EMIT': bool(torch.equal(r132['TOTAL'], r132['LOW'] + r132['HIGH'] + r132['EMIT']))}
        # non-power-of-two spp (info): A scales by float32(1/spp), the backend divides in float64 then rounds
        fa3, fb3 = rtA.frame(camA, 3, sdA).clone(), rB.frame(camA, 3, sdA)
        res['info']['raw_spp3_A_vs_B'] = CX.stat(fb3, fa3)
        INP['A_inproc_raw_frame9_bitwise_spp1_4'] = all(v['frame9_A_vs_B']['bitwise'] for k, v in A.items() if k.startswith('raw_'))
        INP['A_inproc_raw_public_bitwise_spp1_4'] = all(v['public_RAW_A_vs_B_bitwise'] for k, v in A.items() if k.startswith('raw_'))
        CK['plumbing_A_TOTAL_composition'] = all(v['TOTAL_eq_LOW_HIGH_EMIT'] for k, v in A.items() if k.startswith('raw_'))
        # guides (eager on both sides for the comparison of the descriptor content; the cached pipeline path is compared below)
        for m_, xn in (('U', ()), ('G', ('edir',)), ('T', ('edir', 'R1'))):
            A[f'guides_{m_}'] = gcmp(rtA.guides(camA, xn), rB.guides(camA, xn))
        A['guides_D'] = gcmp(rtA.guides(camA, ('edir', 'R1'), corrupt=True), rB.guides(camA, ('edir', 'R1'), corrupt=True))
        INP['A_inproc_guides_non_key_bitwise_UGTD'] = all(A[f'guides_{m_}']['all_non_key_bitwise'] for m_ in 'UGTD')
        INP['A_inproc_guide_keys_bijective_relabel'] = all(A[f'guides_{m_}']['keys']['bijective_relabel'] for m_ in 'UGTD')
        res['info']['guide_keys_bitwise_A_vs_B'] = {m_: A[f'guides_{m_}']['keys']['bitwise'] for m_ in 'UGTD'}
        # reconstruction U / G / T through both pipelines (same cam / spp / sd), realizations 0 and 1
        for m_ in ('U', 'G', 'T'):
            for k in (0, 1):
                plA.set_mode(m_, k); plB.set_mode(m_, k)
                oa, ob = cl(plA.render(camA, 4, sdA)), cl(plB.render(camA, 4, sdA))
                r132 = plB.render132(camA, 4, sdA)
                A[f'recon_{m_}_r{k}'] = {'A_vs_B_bitwise': same(oa, ob), 'A_vs_B': CX.stat(torch.cat(ob), torch.cat(oa)),
                                         'binding': r132['binding']['status'], 'finite': bool(torch.isfinite(oa[0] + oa[1]).all())}
        plA.set_mode('RAW'); plB.set_mode('RAW')
        INP['A_inproc_recon_UGT_bitwise_r0_r1'] = all(A[f'recon_{m_}_r{k}']['A_vs_B_bitwise'] for m_ in 'UGT' for k in (0, 1))
        INP['A_inproc_recon_binding_same_snapshot'] = all(A[f'recon_{m_}_r{k}']['binding'] == 'same_snapshot' for m_ in 'UGT' for k in (0, 1))
        rpA, rpB = XR.ResearchPipeline(rtA), H['ResearchPipeline132'](rB)
        rpA.set_mode('D', 0); rpB.set_mode('D', 0)
        A['research_D'] = {'A_vs_B_bitwise': same(cl(rpA.render(camA, 4, sdA)), cl(rpB.render(camA, 4, sdA)))}
        INP['A_inproc_research_D_bitwise'] = A['research_D']['A_vs_B_bitwise']
        rpA.release(); rpB.release(); plA.release(); plB.release()
        del rpA, rpB, plA, plB
        # integrated scalar table (core132 ECROH2(SCALAR) path computed by the adapter from the checkpoint file; differs from the
        # native table at ~1e-7): info only. Repeated in this process (bitwise?) and saved for the cross-process comparison (phase C).
        rI = H['LR3Renderer132'](be, (640, 360))
        Bs, Bt, recI = rI.set_scalar_h2_from_checkpoint()
        sha_I1 = rI.transport_binding()['content_sha256']
        Bs2, Bt2, _ = rI.set_scalar_h2_from_checkpoint()
        A['integrated_scalar_in_process_repeat'] = {'bitwise': bool(torch.equal(Bs, Bs2) and torch.equal(Bt, Bt2)),
                                                    'rel_l1': L132.rel_l1(Bs2 + Bt2, Bs + Bt), 'max_rel': L132.max_rel_floor(Bs2 + Bt2, Bs + Bt)}
        rI.set_scalar_h2(Bs, Bt, producer='re-install of the first integrated tables')
        A['integrated_scalar_table_vs_native'] = {'rel_l1': L132.rel_l1(Bs + Bt, B_nat), 'max_rel': L132.max_rel_floor(Bs + Bt, B_nat),
                                                  'content_sha256': sha_I1}
        scr = OUT_DEV / 'xri_132_scratch'
        scr.mkdir(parents=True, exist_ok=True)
        np.savez(scr / 'integrated_scalar_A.npz', Bs=Bs.cpu().numpy(), Bt=Bt.cpu().numpy())
        del Bs2, Bt2
        # content binding of the native transport (finding: a table installed by a caller is not trusted by its name)
        bc = {}
        rU = H['LR3Renderer132'](be, (640, 360))
        bc['verified_reinstall_kind'] = rU.set_native_table(B_nat, producer='caller copy of the group A table')
        bc['verified_reinstall_status'] = H['ReconPipeline132'](rU).check_binding132()['status']
        g_ = torch.Generator(device='cpu').manual_seed(1320811)
        bc['random_table_kind'] = rU.set_native_table((torch.rand(B_nat.shape, generator=g_) * 1e3).to(DEV), producer='random (selftest)')
        plU = H['ReconPipeline132'](rU)
        n0_ = len(loads)
        try:
            plU.set_mode('T', 0)
            bc['random_table_refused_without_flag'] = False
        except H['CrossBindingRequired']:
            bc['random_table_refused_without_flag'] = bool(plU.mode == 'RAW' and len(loads) == n0_)
        rb_ = H['ReconPipeline132'](rU, cross_binding=True).check_binding132()
        bc['random_table_with_flag'] = {'status': rb_['status'], 'transport_kind': rb_['renderer_transport']['kind']}
        Bp = B_nat.clone()
        Bp.view(-1)[12345] = torch.nextafter(Bp.view(-1)[12345], Bp.view(-1)[12345] + 1)
        bc['one_ulp_perturbed_table_kind'] = rU.set_native_table(Bp, producer='one-ulp perturbation (selftest)')
        rU.set_lights(P.SceneLights(32))
        bc['verified_table_other_lights_kind'] = rU.set_native_table(B_nat, producer='group A table under SceneLights(32)')
        del rU, plU, Bp
        A['binding_content'] = bc
        CK['A_binding_content_verified'] = bool(bc['verified_reinstall_kind'] == 'native' and bc['verified_reinstall_status'] == 'same_snapshot'
                                                and bc['random_table_kind'] == 'unverified' and bc['random_table_refused_without_flag']
                                                and bc['random_table_with_flag'] == {'status': 'cross_binding', 'transport_kind': 'unverified'}
                                                and bc['one_ulp_perturbed_table_kind'] == 'unverified'
                                                and bc['verified_table_other_lights_kind'] == 'unverified')
        plA, plI = XR.ReconPipeline(rtA), H['ReconPipeline132'](rI)
        A['integrated_table_RAW_vs_A'] = CX.stat(torch.cat(cl(plI.render(camA, 4, sdA))), torch.cat(cl(plA.render(camA, 4, sdA))))
        plA.set_mode('T', 0); plI.set_mode('T', 0)
        A['integrated_table_T_vs_A'] = CX.stat(torch.cat(cl(plI.render(camA, 4, sdA))), torch.cat(cl(plA.render(camA, 4, sdA))))
        plA.release(); plI.release()
        del plA, plI
        # EMIT on an LR3 view that sees the emitter (camera at LD00's origin aimed at the area light's centre; fov 40 deg)
        em_sh = [sh_ for sh_ in be.scene.shapes() if sh_.is_emitter()][0]
        bb_ = em_sh.bbox()
        cen = [float((a_ + b_) / 2) for a_, b_ in zip(bb_.min, bb_.max)]
        camE = {'origin': list(camA['origin']), 'target': cen, 'up': [0.0, 1.0, 0.0], 'fov_deg': 40.0}
        mi = M['mi']
        o_ = mi.Point3f(*camE['origin'])
        dvec = dr.normalize(mi.Point3f(*cen) - o_)
        si_ = be.scene.ray_intersect(mi.Ray3f(o_, mi.Vector3f(dvec)))
        ekey = int(np.asarray(L132.I32(dr.reinterpret_array(L132.U, si_.shape)))[0])
        erad = np.asarray(si_.emitter(be.scene).eval(si_)).reshape(-1)[:3].astype(np.float64)
        em = {'camera': camE, 'emitter_key': ekey, 'emitter_radiance': erad.tolist(), 'center_ray_hits_emitter': bool(np.asarray(si_.shape.is_emitter())[0])}
        plE = H['ReconPipeline132'](rB)
        r_raw = plE.render132(camE, 4, sdA)
        E_raw = r_raw['EMIT'].clone()
        f9 = rB.frame(camE, 4, sdA).clone()
        em['EMIT_nonzero_px'] = int((E_raw.sum(0) > 0).sum())
        em['EMIT_mean'] = float(E_raw.mean())
        gE = rB.guides(camE, ())
        kk = gE['keys'].cpu().numpy()
        hitE = (kk == ekey)
        allp = hitE.all(0); anyp = hitE.any(0)
        Hh_, Ww_ = allp.shape
        pad_all = np.pad(allp, 1, constant_values=False); pad_any = np.pad(anyp, 1, constant_values=False)
        interior = np.ones_like(allp); near = np.zeros_like(anyp)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                interior &= pad_all[1 + dy:1 + dy + Hh_, 1 + dx:1 + dx + Ww_]
                near |= pad_any[1 + dy:1 + dy + Hh_, 1 + dx:1 + dx + Ww_]
        Enp = E_raw.cpu().numpy().astype(np.float64)
        em['interior_emitter_px'] = int(interior.sum())
        em['interior_max_rel_vs_radiance'] = float((np.abs(Enp[:, interior] - erad[:, None]) / erad[:, None]).max()) if interior.any() else None
        em['far_px'] = int((~near).sum())
        em['far_EMIT_max'] = float(Enp[:, ~near].max())
        plE.set_mode('U', 0)
        r_u = plE.render132(camE, 4, sdA)
        lo_, hi_ = lohi(f9)
        ref_u = RU.run_u(plE.nets[XR.ckpt_name('lr3', 'U', 0)], lo_, hi_, 4, plE.cache[('U',)][1], fused=True)
        em['U_EMIT_bitwise_RAW_EMIT'] = bool(torch.equal(r_u['EMIT'], E_raw))
        em['U_LOW_HIGH_eq_eager_on_LOW_HIGH_only'] = same((r_u['LOW'], r_u['HIGH']), ref_u)
        em['U_TOTAL_minus_EMIT_eq_LOW_HIGH'] = bool(torch.equal(r_u['TOTAL'], r_u['LOW'] + r_u['HIGH'] + r_u['EMIT']))
        plE.release()
        del plE, r_u, ref_u, f9
        A['EMIT_visible_emitter'] = em
        CK['A_EMIT_visible_emitter_exact_and_unreconstructed'] = bool(em['center_ray_hits_emitter'] and em['EMIT_nonzero_px'] > 0 and em['interior_emitter_px'] > 0
                                                                      and em['interior_max_rel_vs_radiance'] <= 1e-6 and em['far_EMIT_max'] == 0.0
                                                                      and em['U_EMIT_bitwise_RAW_EMIT'] and em['U_LOW_HIGH_eq_eager_on_LOW_HIGH_only'])
        A['label'] = ('IN-PROCESS SMOKE, NOT EVIDENCE: group A (rtlr3_r117) and group B (lr3_132.LR3Backend) are open in the SAME process, '
                      'where E1 / E2 depend on call history (rel L1 up to 4.7e-5, cause not isolated). Historical-vs-integrated '
                      'evidence is the separate-process harness `xri_132.py --stageB-groupAB --out DIR`.')
        res['group_A_vs_B'] = A
        res['info']['phase_A_seconds'] = time.perf_counter() - t0
        res['info']['mem_after_A'] = devmem()
        save(); log('A', {k: v for k, v in CK.items() if k.startswith('A_')}, 'inproc (non-gating):', INP)

        # ====================================================================================== phase Q1: R1' scalar qualification (i)
        t0 = time.perf_counter()
        q1 = {}
        # (i-a) S = A = 1 functional evaluation of the native table vs the native R1 lane (group A runtime, frozen program)
        gA_T = rtA.guides(camA, ('edir', 'R1'))
        gB_f = rB.guides(camA, ('edir', 'R1'), r1='functional')
        q1['native_table_R1prime_vs_groupA_R1'] = gcmp(gA_T, gB_f)
        gA_D = rtA.guides(camA, ('edir', 'R1'), corrupt=True)
        gB_fD = rB.guides(camA, ('edir', 'R1'), corrupt=True, r1='functional')
        q1['native_table_R1Dprime_vs_groupA_R1D'] = gcmp(gA_D, gB_fD)
        # lane-level: R1' lanes vs native R1 lanes on the integrated renderer itself
        sens = rB._sensor(camA)
        lanes, _ = RT.guide_lanes(be.ctx, be.ctx.scene, sens, rB.res, 4, ('R1',), rB._tr['B_scalar_d'])
        dr.eval(lanes); dr.sync_thread()
        rl = rB._r1_lanes(sens)
        val = rB.eval_functional(rl['pid'], rl['bn'], rl['wl'], rl['x1'])
        nat = torch.stack([lanes[f'r{c}'].torch() for c in range(3)], 1)
        mine = torch.where(rl['fr'][:, None], val, torch.zeros_like(val))
        q1['lane_level_native_table'] = {'rw_bitwise': bool(torch.equal(lanes['rw'].torch(), rl['fr'].float())),
                                         'r_bitwise': bool(torch.equal(nat, mine)), 'lanes': int(nat.shape[0]),
                                         'front_lanes': int(rl['fr'].sum())}
        # (i-b) ECROH2(SCALAR) built from the native checkpoint: R1' (functional Bs + broadcast Bt) vs native lane on Bs + Bt
        g_nat = rI.guides(camA, ('edir', 'R1'), r1='native_table')
        g_fun = rI.guides(camA, ('edir', 'R1'), r1='functional')
        q1['ecroh2_scalar_R1prime_vs_R1'] = gcmp(g_nat, g_fun)
        q1['ecroh2_scalar_R1Dprime_vs_R1D'] = gcmp(rI.guides(camA, ('edir', 'R1'), corrupt=True, r1='native_table'),
                                                   rI.guides(camA, ('edir', 'R1'), corrupt=True, r1='functional'))
        # gating: integrated renderer only (lane level on the native table; ECROH2(SCALAR) native lane vs R1'); the group A guide
        # comparisons run in the same process as the integrated renderer -> non-gating in-process smoke (INP)
        CK['Q1_scalar_R1prime_eq_R1_bitwise'] = bool(q1['ecroh2_scalar_R1prime_vs_R1']['all_non_key_bitwise']
                                                     and q1['lane_level_native_table']['r_bitwise'] and q1['lane_level_native_table']['rw_bitwise'])
        CK['Q1_scalar_R1Dprime_eq_R1D_bitwise'] = bool(q1['ecroh2_scalar_R1Dprime_vs_R1D']['all_non_key_bitwise'])
        INP['A_inproc_Q1_R1prime_vs_groupA_R1'] = bool(q1['native_table_R1prime_vs_groupA_R1']['all_non_key_bitwise'])
        INP['A_inproc_Q1_R1Dprime_vs_groupA_R1D'] = bool(q1['native_table_R1Dprime_vs_groupA_R1D']['all_non_key_bitwise'])
        q1['label'] = ('the group A comparisons in Q1 (native_table_R1prime_vs_groupA_R1 / R1D) run in the same process as the integrated '
                       'renderer: in-process smoke (inproc_smoke_checks A_inproc_Q1_*, NON-GATING), not historical-vs-integrated evidence; '
                       'the gating Q1 checks use the integrated renderer only (lane level + ECROH2(SCALAR))')
        res['Q1_R1prime_scalar'] = q1
        res['info']['phase_Q1_seconds'] = time.perf_counter() - t0
        q1['note'] = ("(i) uses S = A = 1, so h~ = 1 and g = 1 and the einsum is an identity: it checks the patch / bin lane statements "
                      "only; the within-bin coordinates and hats of a non-scalar basis are checked on real camera lanes in phase C "
                      "(C_R1prime_real_lanes_vs_independent_core132)")
        save(); log('Q1', {k: v for k, v in CK.items() if k.startswith('Q1')}, {k: v for k, v in INP.items() if 'Q1' in k})

    if rtA is not None:                       # group A runtime (gen117 CUDA graph pools) is not needed after A / Q1
        del rtA
        rtA = None
        import gc
        gc.collect(); torch.cuda.empty_cache(); dr.flush_malloc_cache()
        res['info']['mem_after_group_A_release'] = devmem()

    # ========================================================================================== phase L: lifecycle (integrated)
    if 'L' in phases:
        # tables for the invalidation steps, produced (and registered as verified) by the adapter's own checkpoint producer before
        # any reconstruction graph is resident (memory)
        rT = H['LR3Renderer132'](be, (640, 360))
        Bs, Bt, _ = rT.set_scalar_h2_from_checkpoint()
        rT.set_lights(P.SceneLights(32))
        Bs32, Bt32, _ = rT.set_scalar_h2_from_checkpoint()
        del rT
        import gc
        gc.collect(); torch.cuda.empty_cache()
        t0 = time.perf_counter()
        Lr = {'steps': []}
        NM = lambda arm, k=0: XR.ckpt_name('lr3', arm, k)  # noqa: E731
        pl = H['ReconPipeline132'](rB, store=XR.CheckpointStore())
        rp = H['ResearchPipeline132'](rB)
        f0 = cl(pl.render(camA, 4, sdA))
        CK['L_raw_holds_nothing_manifest_unread'] = bool(pl.resident() == {'nets': [], 'graphs': [], 'cache_slots': []} and pl.store._m is None
                                                         and not pl.store._verified)
        n_guides0 = rB.n_guide_calls
        for _ in range(3):
            pl.render(camA, 4, sdA)
        CK['L_raw_no_guide_acquisition'] = (rB.n_guide_calls == n_guides0)
        comps = rB.frame(camA, 4, sdA).clone()

        def eager_ref(net, arm, comps_, g, spp=4):
            low, high = lohi(comps_)
            if arm == 'RAW':
                return low, high
            if arm == 'U':
                return RU.run_u(net, low, high, spp, g, fused=True)
            return RX.run_x(net, low, high, spp, g, g['x'])
        first = {}
        for m_ in ('RAW', 'U', 'G', 'T', 'RAW', 'T', 'U'):
            n0, nb0 = len(loads), pl.stats['graph_builds']
            pl.set_mode(m_, 0)
            n_set = len(loads) - n0
            o = cl(pl.render(camA, 4, sdA))
            step = {'mode': m_, 'loads_at_set_mode': n_set, 'loads_at_render': len(loads) - n0 - n_set,
                    'graph_builds': pl.stats['graph_builds'] - nb0, 'resident': pl.resident()}
            if m_ == 'RAW':
                ref = lohi(comps)
            else:
                g = pl.cache[('U',) if m_ == 'U' else PP.XN[m_]][1]
                ref = eager_ref(pl.nets[NM(m_)], m_, comps, g)
            step['graph_vs_eager_bitwise'] = same(o, ref)
            if m_ in first:
                step['revisit_bitwise_vs_first'] = same(o, first[m_])
            else:
                first[m_] = o
            rs = step['resident']
            step['ok'] = bool(n_set == 0 and step['graph_vs_eager_bitwise'] and step.get('revisit_bitwise_vs_first', True)
                              and ((m_ == 'RAW' and rs == {'nets': [], 'graphs': [], 'cache_slots': []} and step['loads_at_render'] == 0)
                                   or (m_ != 'RAW' and rs['nets'] == [NM(m_)] and len(rs['graphs']) == 1 and len(rs['cache_slots']) == 1
                                       and step['loads_at_render'] == 1 and step['graph_builds'] == 1)))
            Lr['steps'].append(step)
        CK['L_RAW_U_G_T_RAW_lazy_evicting_graph_eq_eager'] = all(s_['ok'] for s_ in Lr['steps'])
        pl.set_mode('T', 1)
        o1 = cl(pl.render(camA, 4, sdA))
        CK['L_realization_switch_evicts'] = (pl.resident()['nets'] == [NM('T', 1)] and len(pl.resident()['graphs']) == 1)
        CK['L_realization_switch_graph_eq_eager'] = same(o1, eager_ref(pl.nets[NM('T', 1)], 'T', comps, pl.cache[PP.XN['T']][1]))
        # output-buffer lifetime
        pl.set_mode('T', 0)
        a = pl.render(camA, 4, sdA)
        held, snap = a[0], a[0].clone()
        b = pl.render(camB, 4, sdB)
        Lr['output_ownership'] = {'contract': 'non-RAW outputs are the graph static buffers, valid until the next render() in that mode',
                                  'held_is_next_output_buffer': bool(held.data_ptr() == b[0].data_ptr()),
                                  'held_changed_by_next_render': bool(not torch.equal(held, snap))}
        rr = pl.render132(camA, 4, sdA)
        r2 = pl.render132(camB, 4, sdB)
        Lr['output_ownership']['render132_TOTAL_is_new_tensor'] = bool(rr['TOTAL'].data_ptr() != r2['TOTAL'].data_ptr())
        CK['L_output_buffer_lifetime_contract'] = bool(Lr['output_ownership']['held_is_next_output_buffer'] and Lr['output_ownership']['held_changed_by_next_render']
                                                       and Lr['output_ownership']['render132_TOTAL_is_new_tensor'])
        del a, held, b, rr, r2
        try:
            pl.set_mode('D', 0)
            CK['L_ordinary_refuses_D'] = False
        except ValueError:
            CK['L_ordinary_refuses_D'] = True
        rp.set_mode('D', 0)
        od = cl(rp.render(camA, 4, sdA))
        gD = rp.cache[PP.XN['D']][1]
        CK['L_research_D_graph_eq_eager'] = same(od, eager_ref(rp.nets[NM('D')], 'D', comps, gD))
        CK['L_research_D_cached_guides_eq_fresh'] = CX.g_equal(gD, rB.guides(camA, ('edir', 'R1'), corrupt=True))
        rp.release()
        # repeated activation / release (3 cycles U -> G -> T -> release)
        pl.set_mode('RAW')
        torch.cuda.synchronize()
        base_alloc = torch.cuda.memory_allocated()
        cyc = []
        for _ in range(3):
            for m_ in ('U', 'G', 'T'):
                pl.set_mode(m_, 0)
                pl.render(camA, 4, sdA)
            pl.release()
            torch.cuda.synchronize()
            cyc.append({'alloc': torch.cuda.memory_allocated(), 'reserved': torch.cuda.memory_reserved(), 'resident': pl.resident(), 'mode': pl.mode,
                        'adapter': rB.resident_reconstruction(), 'binding_cleared': pl.binding is None})
        Lr['release_cycles'] = cyc
        CK['L_release_empties_pipeline_returns_RAW'] = all(c_['resident'] == {'nets': [], 'graphs': [], 'cache_slots': []} and c_['mode'] == 'RAW'
                                                           and c_['binding_cleared'] for c_ in cyc)
        CK['L_release_empties_adapter_state'] = all(c_['adapter'] == {'guide_sensors': 0, 'D_table': False, 'perm': False} for c_ in cyc)
        CK['L_no_allocation_growth_release_cycles'] = (cyc[0]['alloc'] == cyc[1]['alloc'] == cyc[2]['alloc'])
        res['info']['L_alloc_after_release_minus_raw_mib'] = (cyc[0]['alloc'] - base_alloc) / 2 ** 20
        # revision-keyed invalidation (multi-residency research pipeline: one slot per descriptor set)
        inv = {}
        rp2 = H['ResearchPipeline132'](rB)

        def touch():
            st0 = dict(rp2.stats)
            for m_ in ('U', 'G', 'T'):
                rp2.set_mode(m_, 0)
                rp2.render(camA, 4, sdA)
            return {'hits': rp2.stats['guide_hits'] - st0['guide_hits'], 'misses': rp2.stats['guide_misses'] - st0['guide_misses']}

        def per_slot():
            out = {}
            for m_ in ('U', 'G', 'T'):
                st0 = dict(rp2.stats)
                rp2.set_mode(m_, 0)
                rp2.render(camA, 4, sdA)
                out[m_] = 'hit' if rp2.stats['guide_hits'] > st0['guide_hits'] else 'miss'
            return out

        def cached_eq_fresh():
            return all(CX.g_equal(rp2.cache[s_][1], rB.guides(camA, xn)) for s_, xn in ((('U',), ()), (('edir',), ('edir',)), (('edir', 'R1'), ('edir', 'R1'))))
        inv['first'] = touch()
        inv['repeat'] = per_slot()
        rv0 = rB.revision_at(camA)
        # transport / H2-state change (a different verified table of the same snapshot): U, G stay valid; T (R1) invalid
        inv['transport_change_kind'] = rB.set_scalar_h2(Bs, Bt, producer='core132 ECROH2(SCALAR) table (lifecycle: H2-state revision change)')
        inv['transport_change'] = {'changed_fields': [f for f in rv0._fields if getattr(rv0, f) != getattr(rB.revision_at(camA), f)], 'slots': per_slot(),
                                   'cached_eq_fresh': cached_eq_fresh()}
        # R1 implementation is part of the R1 slot key: switching r1_impl must not reuse the cached T guides
        st0 = dict(rp2.stats)
        rB.r1_impl = 'functional'
        rp2.set_mode('T', 0)
        r_f = rp2.render132(camA, 4, sdA)
        inv['r1_impl_switch'] = {'T_miss_after_switch': rp2.stats['guide_misses'] - st0['guide_misses'] == 1, 'render132_r1_mode': r_f['r1_mode']}
        rB.r1_impl = None
        st0 = dict(rp2.stats)
        r_n = rp2.render132(camA, 4, sdA)
        inv['r1_impl_switch'].update(T_miss_after_reset=rp2.stats['guide_misses'] - st0['guide_misses'] == 1, render132_r1_mode_reset=r_n['r1_mode'])
        del r_f, r_n
        # source-ENCODING change (SceneLights m 64 -> 32: the sample count of the scene's own emitters; the emitters are unchanged):
        # U valid; G, T invalid by the source revision (a conservative miss for edir, whose content depends on the emitters only).
        # A frame on the stale table is refused.
        rv1 = rB.revision_at(camA)
        g_edir_before = rB.guides(camA, ('edir',))
        rB.set_lights(P.SceneLights(32))
        try:
            rB.frame(camA, 1, sdA)
            inv['stale_transport_frame_refused'] = False
        except RuntimeError:
            inv['stale_transport_frame_refused'] = True
        inv['source_encoding_change_kind'] = rB.set_scalar_h2(Bs32, Bt32, producer='core132 ECROH2(SCALAR) table for SceneLights(32)')
        inv['source_encoding_change'] = {'changed_fields': [f for f in rv1._fields if getattr(rv1, f) != getattr(rB.revision_at(camA), f)],
                                         'slots': per_slot(), 'cached_eq_fresh': cached_eq_fresh(),
                                         'edir_content_unchanged_conservative_miss': CX.g_equal(g_edir_before, rB.guides(camA, ('edir',)))}
        del g_edir_before
        # a real light change (point / spot lights) is not supported by this adapter: refused (edir samples the scene emitters)
        try:
            rB.set_lights([{'pos': [0.0, 1.5, 0.0], 'rgb': [50.0, 50.0, 50.0]}])
            inv['non_scene_lights_refused'] = False
        except ValueError:
            inv['non_scene_lights_refused'] = bool(rB.light_spec == {'kind': 'scene', 'm': 32})
        rB.set_lights(P.SceneLights(64))
        inv['restore_kind'] = rB.set_native_table(B_nat, producer='rtlr3_r117.Runtime table (restored; content verified)')
        # camera change: all slots miss
        st0 = dict(rp2.stats)
        for m_ in ('U', 'G', 'T'):
            rp2.set_mode(m_, 0)
            rp2.render(camB, 4, sdB)
        inv['camera_change_misses'] = rp2.stats['guide_misses'] - st0['guide_misses']
        # resolution change: a new renderer (320 x 180) on the same backend; cache dropped, new graph per resolution, guides == fresh
        rS = H['LR3Renderer132'](be, (320, 180))
        inv['resolution_renderer_kind'] = rS.set_native_table(B_nat, producer='rtlr3_r117.Runtime table (resolution change; content verified)')
        rp2.set_renderer(rS)
        inv['resolution_change_cache_after_set_renderer'] = sorted(rp2.cache)
        outs = {}
        for m_ in ('U', 'G', 'T'):
            rp2.set_mode(m_, 0)
            o = rp2.render(camA, 4, sdA)
            outs[m_] = list(o[0].shape)
        inv['resolution_change_output_shapes'] = outs
        inv['resolution_change_graph_keys'] = sorted(str(k_) for k_ in rp2.graphs)
        inv['resolution_change_cached_eq_fresh'] = all(CX.g_equal(rp2.cache[s_][1], rS.guides(camA, xn)) for s_, xn in
                                                       ((('U',), ()), (('edir',), ('edir',)), (('edir', 'R1'), ('edir', 'R1'))))
        inv['resolution_revision_field'] = [list(rS.revision_at(camA).resolution), list(rB.revision_at(camA).resolution)]
        rp2.release()
        # camera field of the revision identifies the camera record (plan 8.3 tuple), slot keys differ per camera
        inv['camera_revision'] = {'camA': rB.revision_at(camA).camera, 'camB': rB.revision_at(camB).camera,
                                  'slot_keys_differ': all(rB.slot_revision(s_, camA) != rB.slot_revision(s_, camB) for s_ in H['SLOT_FIELDS'])}
        # slot-key matrix (plan 8.3): which slots a change of each revision field invalidates (pure function of the tuple)
        base = rB.revision_at(camA)
        mat = {}
        for f in base._fields:
            alt = base._replace(**{f: ('CHANGED', getattr(base, f))})
            mat[f] = {'/'.join(s_): H['slot_key'](alt, s_) != H['slot_key'](base, s_) for s_ in H['SLOT_FIELDS']}
        inv['slot_invalidation_matrix'] = mat
        want = {'geometry': (1, 1, 1, 1), 'source': (0, 1, 1, 1), 'transport': (0, 0, 1, 1), 'h2_state': (0, 0, 1, 1), 'optical': (0, 1, 1, 1),
                'camera': (1, 1, 1, 1), 'resolution': (1, 1, 1, 1)}
        order = ['U', 'edir', 'edir/R1', 'edir/R1D']
        CK['L_slot_matrix_plan_8_3'] = all(tuple(int(mat[f][o_]) for o_ in order) == w for f, w in want.items())
        Lr['invalidation'] = inv
        CK['L_invalidation_repeat_all_hit'] = inv['repeat'] == {'U': 'hit', 'G': 'hit', 'T': 'hit'}
        CK['L_invalidation_transport_change'] = (inv['transport_change']['slots'] == {'U': 'hit', 'G': 'hit', 'T': 'miss'} and inv['transport_change']['cached_eq_fresh']
                                                 and inv['transport_change_kind'] == 'native')
        CK['L_invalidation_source_encoding_change'] = (inv['source_encoding_change']['slots'] == {'U': 'hit', 'G': 'miss', 'T': 'miss'}
                                                       and inv['source_encoding_change']['cached_eq_fresh'] and inv['stale_transport_frame_refused']
                                                       and inv['source_encoding_change_kind'] == 'native')
        CK['L_non_scene_lights_refused'] = inv['non_scene_lights_refused']
        CK['L_r1_impl_in_slot_key_and_record'] = bool(inv['r1_impl_switch']['T_miss_after_switch'] and inv['r1_impl_switch']['T_miss_after_reset']
                                                      and inv['r1_impl_switch']['render132_r1_mode'] == 'functional'
                                                      and inv['r1_impl_switch']['render132_r1_mode_reset'] == 'native_table')
        CK['L_camera_revision_field_identifies_camera'] = bool(inv['camera_revision']['camA'] != inv['camera_revision']['camB']
                                                               and inv['camera_revision']['slot_keys_differ'])
        CK['L_verified_reinstalls_native'] = bool(inv['restore_kind'] == 'native' and inv['resolution_renderer_kind'] == 'native')
        CK['L_invalidation_camera_change'] = inv['camera_change_misses'] == 3
        CK['L_resolution_change'] = (inv['resolution_change_cache_after_set_renderer'] == [] and all(v == [3, 180, 320] for v in inv['resolution_change_output_shapes'].values())
                                     and inv['resolution_change_cached_eq_fresh'])
        res['lifecycle'] = Lr
        res['info']['phase_L_seconds'] = time.perf_counter() - t0
        res['info']['mem_after_L'] = devmem()
        pl.release()
        del pl, rp, rp2, rS, Bs, Bt, Bs32, Bt32
        save(); log('L', {k: v for k, v in CK.items() if k.startswith('L_')})

    # ========================================================================================== phase C: functional H2 (group C)
    if 'C' in phases:
        t0 = time.perf_counter()
        q2 = {}
        torch.cuda.reset_peak_memory_stats()
        basis = L132.H2_BASIS
        ch = be.chart(basis)
        gs = be.geostate(DEV)
        torch.manual_seed(1320901)
        nat = C.M86.ECRO().to(DEV)
        nat.mat_states = torch.as_tensor(be.npz['rows'], device=DEV)
        h2 = C.ECROH2(basis, native=nat).to(DEV)
        with torch.no_grad():
            h2.head_phi[-1].weight.mul_(10.0)                       # undo the near-uniform 0.1 start: a non-uniform random phi
            h2.head_phi[-1].bias.normal_(0.0, 0.5)
        model_sha = C.sha256_state_dict(h2.state_dict())
        rel = be.relation(basis, dev=DEV)
        s, sg = be.source(P.SceneLights(64), basis)
        mass = torch.as_tensor(ch.mass, device=DEV, dtype=torch.float32)
        with torch.no_grad():
            f = h2.factors(gs)
            out = C.apply_h2(f, gs, rel, torch.as_tensor(sg, device=DEV)[None], mass, basis)
            del rel
            bf = L132.outgoing_coeffs_blocked(f, out['y_single'])[0].contiguous()
            Bs_f, Bt_f = C.bin_mean_tables(f, out['y_single'], out['y_tail'], mass)
            # negative control of Q2 (ii): the same table with the RAW exact masses (before the active-node renormalisation)
            Bs_raw, _ = C.bin_mean_tables(f, out['y_single'], out['y_tail'], torch.as_tensor(ch.raw_mass, device=DEV, dtype=torch.float32))
        Bs_f, Bt_f = Bs_f[0].contiguous(), Bt_f[0].contiguous()
        Bs_raw = Bs_raw[0].contiguous()
        res['info']['mem_peak_functional_apply'] = devmem()
        phi = f['phi']
        q2['phi_stats'] = {'min': float(phi.min()), 'max': float(phi.max()), 'mass_norm_err': float(((phi * h2.mu).sum(-1) - 1).abs().max())}
        q2['model'] = {'seed': 1320901, 'init': 'model86.ECRO default init (seeded) + ECROH2 phi head (last layer x10, bias N(0, 0.5))', 'model_sha256': model_sha}
        del out, f
        import gc
        gc.collect(); torch.cuda.empty_cache()
        res['info']['mem_after_functional_apply'] = devmem()
        rC = H['LR3Renderer132'](be, (640, 360))
        rC.set_functional_h2(bf, Bt_f, ch, Bs_f, Bt_f, model_sha, producer='random-init functional ECROH2 (selftest only)',
                             prov=[C.Prov('core132.apply_h2', 'functional', checkpoint=model_sha, revisions=be.revision(), note='random-init (selftest)')])
        # (ii) exact bin / patch mean of R1' == the H2 scalar table Bs + Bt.
        #      Spatial measure: the EXACT chart measure, i.e. the true surface area of the patch's mesh102 pieces (lr3_132.LR3Backend.fan:
        #      the pieces split at the tent-cell lines, core132.fan_cells), degree-5 Dunavant rule on every fan triangle (exact for the
        #      bilinear h~ on cells whose corner nodes are all active / all inactive) and `q2_level` midpoint subdivisions on mixed cells
        #      (h~ rational there; the level vs level + 1 difference of the h~ patch means is reported as the quadrature bound). The
        #      chart masses in the table are core132.exact_chart_masses (same pieces, same hats, level mass_level + 1 on mixed cells).
        #      R1' depends on x1 only through Chart.uv, so every rule point (u, v) is evaluated at its lift onto the patch tangent plane
        #      x1 = cen + alpha t + beta b (Gram solve; round-trip error of Chart.uv reported and bounded).
        #      Angular: exact within-bin quadrature for the tent hats (midpoints of the (az - 1) x (ap - 1) linear pieces, equal weights).
        #      Evaluation: the production path rC.eval_functional pointwise (hats, bin, within-bin coordinates, einsum), float64 mean.
        #      Negative controls (the same check function must return False): table with the RAW masses (active-node rule dropped);
        #      functional state with one coefficient per bin perturbed by 1 % on 6 patches. Info: the former Monte Carlo estimator.
        rng = np.random.default_rng(1320902)
        act = ch.active
        fan = be.fan(basis)
        mixm = C.mixed_cell_mask(fan, act, basis)
        n_tri = np.bincount(fan.pid.cpu().numpy(), minlength=be.N)
        n_mix = np.bincount(fan.pid.cpu().numpy(), weights=mixm.cpu().numpy().astype(np.float64), minlength=be.N)
        mixed_p = np.flatnonzero(n_mix > 0)
        inact_nomix = np.flatnonzero((~act.all(1)) & (n_mix == 0))
        pats = np.unique(np.concatenate([rng.choice(be.N, 40, replace=False),
                                         rng.choice(mixed_p, min(8, mixed_p.size), replace=False),
                                         inact_nomix[:4]]))
        q2_level = 2
        lam5 = torch.as_tensor(C.TRI_RULE5_PTS, device=fan.uv.device)
        qw5 = torch.as_tensor(C.TRI_RULE5_W, device=fan.uv.device)
        cen_t, t_t, b_t, lo_t, hi_t = (torch.as_tensor(np.asarray(x_, np.float64), device=DEV) for x_ in (ch.cen, ch.t, ch.b, ch.lo, ch.hi))

        def spatial_rule(p_, level_mixed):
            """rule points (lifted x1 [M, 3] float64) and weights [M] (sum 1 = patch-area mean) of patch p_ over its fan triangles."""
            selp = fan.pid == int(p_)
            A_p = fan.w[selp].sum()
            uvs, ws = [], []
            for msk, lev in ((selp & ~mixm, 0), (selp & mixm, level_mixed)):
                if not bool(msk.any()):
                    continue
                u3, w3 = C._subdivide(fan.uv[msk], fan.w[msk], lev)
                qq = torch.einsum('pj,qjc->qpc', lam5, u3)
                uvs.append(qq.reshape(-1, 2)); ws.append((qw5.view(1, 7) * w3.view(-1, 1)).reshape(-1))
            uv_ = torch.cat(uvs).to(DEV); w_ = (torch.cat(ws) / A_p).to(DEV)
            tt_, bb_ = t_t[int(p_)], b_t[int(p_)]
            ext_ = hi_t[int(p_)] - lo_t[int(p_)]
            ct_ = lo_t[int(p_), 0] + uv_[:, 0] * torch.clamp(ext_[0], min=1e-12)
            cb_ = lo_t[int(p_), 1] + uv_[:, 1] * torch.clamp(ext_[1], min=1e-12)
            g11, g12, g22 = (tt_ * tt_).sum(), (tt_ * bb_).sum(), (bb_ * bb_).sum()
            det = g11 * g22 - g12 * g12
            al = (g22 * ct_ - g12 * cb_) / det; be_ = (g11 * cb_ - g12 * ct_) / det
            X_ = cen_t[int(p_)] + al[:, None] * tt_ + be_[:, None] * bb_
            u2, v2 = ch.uv(torch.full((X_.shape[0],), int(p_), device=DEV, dtype=torch.long), X_)
            rt_ = float(torch.maximum((u2 - uv_[:, 0]).abs(), (v2 - uv_[:, 1]).abs()).max())
            return X_, w_, rt_, float(A_p)
        qz = (np.arange(basis.az - 1) + 0.5) / (basis.az - 1) if basis.az > 1 else np.array([0.5])
        qp = (np.arange(basis.ap - 1) + 0.5) / (basis.ap - 1) if basis.ap > 1 else np.array([0.5])
        TZ, TP = np.meshgrid(qz, qp, indexing='ij'); TZ, TP = TZ.ravel(), TP.ravel()
        nq = TZ.size
        NBn = 64
        bins = np.arange(NBn)
        iz, ip = bins // 16, bins % 16
        zz = (iz[:, None] + TZ[None]) / 4.0
        ph = (ip[:, None] + TP[None]) * (2 * np.pi / 16) - np.pi
        rr = np.sqrt(np.maximum(1 - zz * zz, 0))
        wl_b = np.stack([rr * np.cos(ph), rr * np.sin(ph), zz], -1).reshape(-1, 3)       # [64 * nq, 3]
        bn_b = np.repeat(bins, nq)
        Mq = wl_b.shape[0]
        wl_t = torch.as_tensor(wl_b, device=DEV, dtype=torch.float32)
        bn_t = torch.as_tensor(bn_b, device=DEV, dtype=torch.long)
        b2, _, _ = C.bin_local(wl_t[:, 0], wl_t[:, 1], wl_t[:, 2])
        bin_ok = bool(torch.equal(b2, bn_t))
        last_v = {}

        def patch_mean(p_, X_, w_):
            """sum_x w_x mean_q R1'(x, d_q) per bin through rC.eval_functional (production path) -> [64, 3] float64 (numpy)."""
            acc = torch.zeros(NBn, 3, device=DEV, dtype=torch.float64)
            blk = max(1, (1 << 20) // Mq)
            for a_ in range(0, X_.shape[0], blk):
                Xb, wb = X_[a_:a_ + blk], w_[a_:a_ + blk]
                n_ = Xb.shape[0]
                v_ = rC.eval_functional(torch.full((n_ * Mq,), int(p_), device=DEV, dtype=torch.long), bn_t.repeat(n_), wl_t.repeat(n_, 1),
                                        Xb.repeat_interleave(Mq, 0)).double().view(n_, NBn, nq, 3)
                acc += torch.einsum('n,nbqc->bc', wb, v_) / nq
                last_v['v'] = v_
            return acc.cpu().numpy()

        def q2_ok(rec_, tab_):
            return bool(bin_ok and L132.max_rel_floor(rec_, tab_) <= 1e-5)
        rec_mean = np.zeros((len(pats), NBn, 3), np.float64)
        rule_pts, rt_err, lvl_diff = [], 0.0, 0.0
        hfn = lambda p_, u_, v_: ch.hats(p_, u_, v_)  # noqa: E731
        rules = {}
        for j, p_ in enumerate(pats):
            X_, w_, rte, A_p = spatial_rule(p_, q2_level)
            rules[int(p_)] = (X_, w_)
            rule_pts.append(int(X_.shape[0])); rt_err = max(rt_err, rte)
            rec_mean[j] = patch_mean(p_, X_, w_)
        # quadrature bound on mixed cells: h~ patch means at q2_level vs q2_level + 1 (and vs the chart's own exact masses)
        pats_t = torch.as_tensor(pats, device=fan.pid.device)
        selm = mixm & torch.isin(fan.pid, pats_t)
        A_all = torch.zeros(be.N, dtype=torch.float64, device=fan.w.device).index_add_(0, fan.pid, fan.w)
        selp_all = torch.isin(fan.pid, pats_t)
        base_ = C.fan_integrate(fan, hfn, be.N, sel=selp_all & ~mixm)
        mL = C.fan_integrate(fan, hfn, be.N, level=q2_level, sel=selm)
        mL1 = C.fan_integrate(fan, hfn, be.N, level=q2_level + 1, sel=selm)
        Ainv = 1.0 / A_all.clamp(min=1e-300).view(-1, 1)
        lvl_diff = float(((mL1 - mL) * Ainv)[pats_t].abs().max())
        m_q2 = ((base_ + mL) * Ainv)[pats_t].cpu().numpy()
        mass_vs_chart = float(np.abs(m_q2 - np.asarray(ch.mass, np.float64)[pats]).max())
        tab = (Bs_f + Bt_f)[torch.as_tensor(pats, device=DEV)].double().cpu().numpy()
        d = np.abs(rec_mean - tab)
        q2['ii_bin_patch_mean'] = {
            'patches': len(pats), 'patches_with_inactive_nodes': int((~act[pats].all(1)).sum()),
            'patches_with_mixed_cells': int((n_mix[pats] > 0).sum()), 'fan_triangles': int(n_tri[pats].sum()),
            'mixed_fan_triangles': int(n_mix[pats].sum()), 'spatial_rule': f'Dunavant degree 5 (7 points) per fan triangle; mixed cells: {q2_level} midpoint subdivisions',
            'spatial_points': int(sum(rule_pts)), 'spatial_points_per_patch': {'min': min(rule_pts), 'max': max(rule_pts)},
            'angular_points_per_bin': nq, 'directions_in_their_bin': bin_ok,
            'uv_lift_roundtrip_max_abs': rt_err, 'mixed_cell_level_diff_max_abs (h~ patch means, level vs level+1)': lvl_diff,
            'h_tilde_patch_mean_vs_chart_mass_max_abs': mass_vs_chart,
            'rel_l1': float(d.sum() / np.abs(tab).sum()), 'max_rel_floor': L132.max_rel_floor(rec_mean, tab),
            'max_abs': float(d.max()), 'tolerance_max_rel': 1e-5,
            'note': 'float32 per-point evaluation (rC.eval_functional), float64 weighted mean over the exact piece quadrature; the '
                    'table is the float32 bin_mean_tables output with the exact chart masses',
            'scope': 'the reference uses the same cached fan (be.fan), core132._subdivide and TRI_RULE5 as the chart masses: this checks '
                     'the evaluation path against bin_mean_tables + active-node masses, NOT the fan geometry / areas (covered by the '
                     'lr3_132 area / full-rectangle / MC checks and by ii_b_chart_mass_vs_independent_sampler)'}
        # functional is not the scalar: the within-patch / within-bin variation of R1' is non-trivial (sanity: not a broadcast)
        vv = last_v['v'].cpu().numpy()
        q2['ii_within_variation'] = {'rel_sd_over_points': float(np.std(vv, axis=(0, 2)).mean() / max(np.abs(vv).mean(), 1e-300))}
        del vv
        # negative controls (the check function q2_ok must return False)
        nc = {}
        tab_raw = (Bs_raw + Bt_f)[torch.as_tensor(pats, device=DEV)].double().cpu().numpy()
        nc['raw_mass_table'] = {'max_rel_floor': L132.max_rel_floor(rec_mean, tab_raw), 'check_returns': q2_ok(rec_mean, tab_raw),
                                'what': 'table built with the raw exact masses (active-node rule dropped); differs on patches with inactive nodes'}
        cpats = [int(p_) for p_ in pats if n_mix[p_] == 0 and act[p_].all()][:6]     # every node active: the perturbed node is visible
        sc_, ac_ = basis.S // 2, basis.A // 2
        jj = [int(np.flatnonzero(pats == p_)[0]) for p_ in cpats]
        bsg = rC._tr['b_single']
        idx_t = torch.as_tensor(cpats, device=DEV)
        keep = bsg[idx_t, sc_, :, ac_].clone()
        bsg[idx_t, sc_, :, ac_] = keep * 1.01
        try:
            rec_p = np.stack([patch_mean(p_, *rules[p_]) for p_ in cpats])
        finally:
            bsg[idx_t, sc_, :, ac_] = keep
        restored = bool(torch.equal(bsg[idx_t, sc_, :, ac_], keep))
        nc['perturbed_state_1pct'] = {'patches': cpats, 'node': [sc_, ac_], 'max_rel_floor': L132.max_rel_floor(rec_p, tab[jj]),
                                      'check_returns': q2_ok(rec_p, tab[jj]), 'state_restored_bitwise': restored,
                                      'unperturbed_same_patches_check_returns': q2_ok(rec_mean[jj], tab[jj])}
        del keep, rec_p
        # info: the former Monte Carlo estimator (n_mass area-uniform samples per patch, mass_seed) on the same patches
        pid_m, p_m = be._patch_samples(be.cfg['n_mass'], be.cfg['mass_seed'])
        rec_mc = np.zeros_like(rec_mean)
        for j, p_ in enumerate(pats):
            selx = np.flatnonzero(pid_m == p_)
            Xm = torch.as_tensor(p_m[selx], device=DEV, dtype=torch.float64)
            rec_mc[j] = patch_mean(p_, Xm, torch.full((Xm.shape[0],), 1.0 / Xm.shape[0], device=DEV, dtype=torch.float64))
        q2['info_former_mc_estimator'] = {'samples_per_patch': be.cfg['n_mass'], 'max_rel_floor_vs_table': L132.max_rel_floor(rec_mc, tab),
                                          'rel_l1_vs_table': float(np.abs(rec_mc - tab).sum() / np.abs(tab).sum()),
                                          'check_returns': q2_ok(rec_mc, tab)}
        del pid_m, p_m, rec_mc, rules
        q2['ii_negative_controls'] = nc
        CK['Q2_R1prime_bin_patch_mean_eq_H2_table'] = bool(q2_ok(rec_mean, tab) and rt_err <= 1e-9 and lvl_diff <= 1e-8)
        CK['Q2_negative_controls_fail'] = bool((not nc['raw_mass_table']['check_returns']) and (not nc['perturbed_state_1pct']['check_returns'])
                                               and nc['perturbed_state_1pct']['state_restored_bitwise']
                                               and nc['perturbed_state_1pct']['unperturbed_same_patches_check_returns'])
        del Bs_raw
        # (ii-b) SCOPE of (ii): its reference patch mean uses the SAME fan pieces (be.fan / core132.fan_cells), _subdivide and
        #      TRI_RULE5 as the table's exact chart masses, so (ii) checks the evaluation path (eval_functional / outgoing_coeffs_blocked
        #      vs bin_mean_tables + active-node masses), NOT the fan geometry or areas. The fan geometry is covered by lr3_132's own area
        #      checks (area_rel_err_vs_patch_area, full-rectangle analytic masses, MC comparison) and here by an INDEPENDENT sampler:
        #      pt114a.Ctx.patch_point (area-uniform over the mesh102 pieces through its float32 piece CDF; no fan, no clipping, no
        #      quadrature), n_q2mc points per Q2 patch (PCG32 initstate 1320905 + j, initseq j * n_q2mc), raw-hat and h~ sample means
        #      vs ch.raw_mass / ch.mass, z per node from the sample sd. Gate: max |z| <= 5 (about 470 nodes; P(max |z| > 5 | exact)
        #      ~ 3e-4) and nodes with zero sample sd within 1e-9 of the exact mass. Negative control (the same check function must
        #      return False): raw masses integrated over a fan whose triangle areas are tilted by 1 + 0.2 (u_centroid - 0.5).
        t_mc = time.perf_counter()
        mi_ = M['mi']
        n_q2mc = 1 << 17
        S_ = basis.S
        mc_m = {'raw': np.zeros((len(pats), S_)), 'tilde': np.zeros((len(pats), S_))}
        mc_se = {'raw': np.zeros((len(pats), S_)), 'tilde': np.zeros((len(pats), S_))}
        for j, p_ in enumerate(pats):
            pid_d = dr.zeros(L132.U, n_q2mc) + int(p_)
            rng_ = mi_.PCG32(size=n_q2mc, initstate=mi_.UInt64(1320905 + j), initseq=mi_.UInt64(j * n_q2mc))
            pm_, _, _ = be.ctx.patch_point(pid_d, rng_.next_float32(), rng_.next_float32())
            dr.eval(pm_); dr.sync_thread()
            Xs = torch.as_tensor(np.stack([np.asarray(pm_.x), np.asarray(pm_.y), np.asarray(pm_.z)], 1).astype(np.float64), device=DEV)
            pid_s = torch.full((n_q2mc,), int(p_), device=DEV, dtype=torch.long)
            us, vs = ch.uv(pid_s, Xs)
            for nm_, hh in (('raw', basis.spatial(us, vs).double()), ('tilde', ch.hats(pid_s, us, vs).double())):
                mc_m[nm_][j] = hh.mean(0).cpu().numpy()
                mc_se[nm_][j] = (hh.std(0, unbiased=True) / np.sqrt(n_q2mc)).cpu().numpy()
            del pm_, Xs, us, vs, hh
        dr.flush_malloc_cache()

        def mc_ok(nm_, exact_):
            se_, mm_ = mc_se[nm_], mc_m[nm_]
            pos = se_ > 0
            z_ = (mm_ - exact_)[pos] / se_[pos]
            zero_ok = bool(np.all(np.abs((mm_ - exact_)[~pos]) <= 1e-9))
            return {'max_abs_z': float(np.abs(z_).max()), 'mean_z': float(z_.mean()), 'rms_z': float(np.sqrt((z_ ** 2).mean())),
                    'nodes_with_sd': int(pos.sum()), 'nodes_zero_sd': int((~pos).sum()), 'zero_sd_nodes_match': zero_ok,
                    'max_abs_diff': float(np.abs(mm_ - exact_).max()), 'check_returns': bool(zero_ok and np.abs(z_).max() <= 5.0)}
        mcq = {'samples_per_patch': n_q2mc, 'sampler': 'pt114a.Ctx.patch_point (independent of core132.fan_cells / exact_chart_masses)',
               'raw_vs_exact': mc_ok('raw', np.asarray(ch.raw_mass, np.float64)[pats]),
               'tilde_vs_exact': mc_ok('tilde', np.asarray(ch.mass, np.float64)[pats])}
        cu_ = fan.uv[:, :, 0].mean(1)
        fan_bad = C.Fan(fan.uv, fan.w * (1.0 + 0.2 * (cu_ - 0.5)), fan.pid, fan.cell, {})
        A_bad = torch.zeros(be.N, dtype=torch.float64, device=fan.w.device).index_add_(0, fan_bad.pid, fan_bad.w)
        raw_bad = (C.fan_integrate(fan_bad, lambda p__, u__, v__: basis.spatial(u__, v__), be.N, sel=selp_all)
                   / A_bad.clamp(min=1e-300).view(-1, 1))[pats_t].cpu().numpy()
        mcq['negative_control_tilted_fan_areas'] = {**mc_ok('raw', raw_bad), 'tilt': '1 + 0.2 (u_centroid - 0.5)',
                                                    'raw_mass_change_max_abs': float(np.abs(raw_bad - np.asarray(ch.raw_mass, np.float64)[pats]).max())}
        del fan_bad, A_bad, raw_bad, cu_
        mcq['seconds'] = time.perf_counter() - t_mc
        q2['ii_b_chart_mass_vs_independent_sampler'] = mcq
        CK['Q2_chart_masses_vs_independent_sampler'] = bool(mcq['raw_vs_exact']['check_returns'] and mcq['tilde_vs_exact']['check_returns']
                                                            and not mcq['negative_control_tilted_fan_areas']['check_returns'])
        # R1' on REAL camera lanes (non-scalar basis) vs an independent per-lane core132 evaluation: bin and within-bin coordinates
        # from core132.bin_local (not ctx.bin_of / lr3_132.within_bin), Chart.uv + Chart.hats, Basis.angular, einsum in float64.
        # Lanes where the native Dr.Jit bin and bin_local disagree (bin boundaries) and out-of-box / fallback lanes are counted.
        sens_ = rC._sensor(camA)
        rl = rC._r1_lanes(sens_)
        idx = rl['fr'].nonzero().squeeze(1)
        pidl, bnl, wll, x1l = rl['pid'][idx], rl['bn'][idx], rl['wl'][idx], rl['x1'][idx]
        val = rC.eval_functional(pidl, bnl, wll, x1l)
        nl = int(idx.numel())
        agree_n = 0; dis_n = 0; oob = 0; fbk = 0
        sad = 0.0; sref = 0.0; mrel = 0.0; dis_sad = 0.0; dis_sref = 0.0
        act_t = torch.as_tensor(ch.active, device=DEV)
        bsg64 = None
        ck_ = 1 << 17
        vmax = float(val.abs().max())
        for a_ in range(0, nl, ck_):
            sl = slice(a_, min(nl, a_ + ck_))
            w64 = wll[sl].double()
            b2, tz2, tp2 = C.bin_local(w64[:, 0], w64[:, 1], w64[:, 2])
            u_, v_ = ch.uv(pidl[sl], x1l[sl])
            oob += int(((u_ < 0) | (u_ > 1) | (v_ < 0) | (v_ > 1)).sum())
            hraw = basis.spatial(u_, v_)
            fbk += int(((hraw * act_t[pidl[sl]].to(hraw.dtype)).sum(-1) <= 0).sum())
            hh = ch.hats(pidl[sl], u_, v_)
            gg = basis.angular(tz2, tp2)
            ref = torch.einsum('ms,ma,msac->mc', hh, gg, bf[pidl[sl], :, b2].double()) + Bt_f[pidl[sl], b2].double()
            got = val[sl].double()
            ag = b2 == bnl[sl]
            agree_n += int(ag.sum()); dis_n += int((~ag).sum())
            dd = (got - ref).abs()
            sad += float(dd[ag].sum()); sref += float(ref[ag].abs().sum())
            if ag.any():
                mrel = max(mrel, float((dd[ag] / ref[ag].abs().clamp(min=1e-6 * vmax)).max()))
            dis_sad += float(dd[~ag].sum()); dis_sref += float(ref[~ag].abs().sum())
        q2['real_lanes'] = {'camera': 'LD00', 'front_lanes': nl, 'bin_agree_lanes': agree_n, 'bin_boundary_disagree_lanes': dis_n,
                            'out_of_box_lanes': oob, 'fallback_lanes_raw_hats_on_inactive_only': fbk,
                            'agree_rel_l1': sad / max(sref, 1e-300), 'agree_max_rel_floor': mrel, 'tolerance_max_rel': 1e-5,
                            'disagree_rel_l1_vs_independent_own_bin': (dis_sad / max(dis_sref, 1e-300)) if dis_n else None,
                            'note': 'disagreeing lanes: R1\' reads the native statements\' bin (Dr.Jit float32) with clamped within-bin coordinates '
                                    '(lr3_132.within_bin); the independent evaluation uses its own float64 bin: not expected to match there'}
        CK['C_R1prime_real_lanes_vs_independent_core132'] = bool(agree_n > 0 and mrel <= 1e-5)
        del rl, idx, pidl, bnl, wll, x1l, val
        # cross_binding: refused without the flag (pipeline stays RAW, nothing loaded), recorded with it
        cb = {}
        plC = H['ReconPipeline132'](rC)
        n0 = len(loads)
        try:
            plC.set_mode('U', 0)
            cb['refused_without_flag'] = False
        except H['CrossBindingRequired']:
            cb['refused_without_flag'] = bool(plC.mode == 'RAW' and len(loads) == n0 and plC.resident()['nets'] == [])
        r_raw = plC.render132(camA, 1, sdA)
        cb['RAW_allowed_without_flag'] = (r_raw['binding']['status'] == 'RAW (no checkpoint read)')
        plX = H['ReconPipeline132'](rC, cross_binding=True)
        outs = {}
        for m_ in ('U', 'G', 'T'):
            plX.set_mode(m_, 0)
            r = plX.render132(camA, 4, sdA)
            outs[m_] = {'binding': r['binding']['status'], 'label': r['binding']['label'], 'finite': bool(torch.isfinite(r['TOTAL']).all()),
                        'mean_LOW_HIGH': [float(r['LOW'].mean()), float(r['HIGH'].mean())]}
        cb['with_flag'] = outs
        g_T = plX.cache[PP.XN['T']][1]
        cb['T_R1_field_is_R1prime'] = rC.r1_mode() == 'functional'
        # the T descriptor on the H2 state differs from the bin-mean scalar table lookup (R1' is not silently the scalar table)
        g_tab = rC.guides(camA, ('edir', 'R1'), r1='native_table')
        cb['R1prime_field_differs_from_bin_mean_table_field'] = not CX.g_equal(g_T, g_tab)
        rpX = H['ResearchPipeline132'](rC, cross_binding=True)
        rpX.set_mode('D', 0)
        rD = rpX.render132(camA, 4, sdA)
        cb['research_D_on_R1Dprime'] = {'binding': rD['binding']['status'], 'finite': bool(torch.isfinite(rD['TOTAL']).all())}
        rpX.release()
        # transport switch after activation: native pipeline with U resident, renderer switched to H2 -> next frame refused
        rN = H['LR3Renderer132'](be, (640, 360))
        Bs, Bt, _ = rN.set_scalar_h2_from_checkpoint()
        # cross-process reproducibility of the integrated scalar tables (phase A child saved its tables)
        pA = OUT_DEV / 'xri_132_scratch' / 'integrated_scalar_A.npz'
        if pA.exists():
            zA = np.load(pA)
            BsA, BtA = torch.as_tensor(zA['Bs'], device=DEV), torch.as_tensor(zA['Bt'], device=DEV)
            res['info']['integrated_scalar_cross_process'] = {'bitwise': bool(torch.equal(BsA, Bs) and torch.equal(BtA, Bt)),
                                                              'rel_l1': L132.rel_l1(Bs + Bt, BsA + BtA), 'max_rel': L132.max_rel_floor(Bs + Bt, BsA + BtA)}
            del zA, BsA, BtA
        plN = H['ReconPipeline132'](rN)
        plN.set_mode('U', 0)
        plN.render(camA, 4, sdA)
        rN.set_functional_h2(bf, Bt_f, ch, Bs_f, Bt_f, model_sha, producer='random-init functional ECROH2 (switch test)')
        try:
            plN.render(camA, 4, sdA)
            cb['transport_switch_after_activation_refused'] = False
        except H['CrossBindingRequired']:
            cb['transport_switch_after_activation_refused'] = True
        plN.release(); plX.release()
        CK['C_cross_binding_refused_without_flag'] = bool(cb['refused_without_flag'] and cb['RAW_allowed_without_flag'])
        CK['C_cross_binding_recorded_with_flag'] = all(v['binding'] == 'cross_binding' and v['finite'] for v in outs.values())
        CK['C_transport_switch_not_silently_reused'] = cb['transport_switch_after_activation_refused']
        CK['C_T_uses_R1prime'] = bool(cb['T_R1_field_is_R1prime'] and cb['R1prime_field_differs_from_bin_mean_table_field'])
        # H2 RAW frame: IFACE132 record consistency (HIGH = HIGH_single + HIGH_tail; EMIT separate)
        fr = rC.frame(camA, 1, sdA)
        ic = iface_frame_check({'components': rC.last['components'], 'events': rC.last['events'], 'frame_xri': fr.cpu().numpy()})
        cb['iface_frame_check_H2'] = ic
        CK['C_iface_frame_check_H2'] = bool(ic['ok'])
        res['Q2_R1prime_functional'] = q2
        res['group_C_cross_binding'] = cb
        res['info']['phase_C_seconds'] = time.perf_counter() - t0
        res['info']['mem_after_C'] = devmem()
        del plC, plX, plN, rpX, bf, rC, rN
        import gc
        gc.collect(); torch.cuda.empty_cache()
        save(); log('C', {k: v for k, v in CK.items() if k.startswith(('Q2', 'C_'))})

    # ========================================================================================== phase R: RAW-overhead smoke
    if 'R' in phases:
        t0 = time.perf_counter()
        # WL118A method: A0 / A1 = Main's own native frame (group A runtime), Q = historical public RAW, I = integrated adapter frame,
        # B = WL132 public RAW (rB carries the verified group A table). Smoke only: no exclusivity gate, few blocks, no decision.
        rtR = XR.open_renderer('lr3', res=(640, 360))
        rB.set_native_from_runtime(rtR)
        res['info']['mem_after_group_A_runtime_R'] = devmem()
        ro = H['raw_overhead'](rtR, rB, 2, raw_blocks, gate=False, log=log)
        ro['rule_output_on_smoke_not_a_decision'] = ro.pop('decision_B_over_A0_1p05')
        res['raw_overhead_smoke'] = {**ro, 'note': f'SMOKE ONLY ({raw_blocks} measured blocks, 2 warm-up; label orders not balanced; no '
                                                   'exclusivity gate on a shared GPU): no decision. The full measurement is '
                                                   '`python xri_132.py --raw-overhead` (12 warm-up + 120 measured blocks, exclusivity gate).'}
        CK['R_smoke_checks_before_after'] = bool(ro['checks_before']['ok'] and ro['checks_after']['ok'])
        res['info']['phase_R_seconds'] = time.perf_counter() - t0
        save(); log('R', ro['median_ms'], {k: v['ratio'] for k, v in ro['ratios'].items()})
        del rtR

    # ========================================================================================== phase U: bundles
    if 'U' in phases:
        t0 = time.perf_counter()
        bu = {}
        root = OUT_DEV / 'xri_132_bundles'               # this work package's own scratch bundles: recreated on every run
        if root.exists():
            import shutil
            shutil.rmtree(root)
        root.mkdir(parents=True)
        Hh, Ww = 64, 64
        g = np.random.default_rng(1320903)
        comps = {k: g.random((Hh, Ww, 3)).astype(np.float32) for k in ('EMIT', 'E1', 'E2', 'HIGH_single', 'HIGH_tail')}
        fx = np.concatenate([comps['E1'].transpose(2, 0, 1), comps['E2'].transpose(2, 0, 1),
                             (comps['HIGH_single'] + comps['HIGH_tail']).transpose(2, 0, 1)]).astype(np.float32)
        ev_syn = {'EMIT': 0, 'E1': 1, 'E2': 2, 'HIGH_single': 3, 'HIGH_tail': '>=4'}
        frame = {'components': comps, 'events': ev_syn, 'frame_xri': fx, 'xri_mapping': xri_mapping_from_events(ev_syn, comps),
                 'provenance': [{'producer': 'xri_132 selftest (synthetic)', 'representation': 'synthetic'}], 'note': 'synthetic round trip'}
        # IFACE132 slot check discriminates (plan 8.1 / optical_132.xri_mapping): an optical frame with an event-2 domain tag in the E2
        # slot and an event-3 domain tag in HIGH passes; dropping the optical LOW tag, adding EMIT to a slot, a wrong declared mapping
        # or an undeterminable class fail; the lr3_132 parity alternative (HIGH_native beside HIGH_single) is excluded, not added.
        ic = {}
        oc = {k: g.random((Hh, Ww, 3)).astype(np.float32) for k in ('EMIT', 'E1', 'E2', 'OPT1_FIX_R', 'HIGH_single', 'OPT1_FIX_TT', 'HIGH_tail')}
        oev = {'EMIT': 0, 'E1': 1, 'E2': 2, 'OPT1_FIX_R': 2, 'HIGH_single': 3, 'OPT1_FIX_TT': 3, 'HIGH_tail': '>=4'}
        T_ = lambda k: oc[k].transpose(2, 0, 1)  # noqa: E731
        ofx = np.concatenate([T_('E1'), T_('E2') + T_('OPT1_FIX_R'), T_('HIGH_single') + T_('OPT1_FIX_TT') + T_('HIGH_tail')]).astype(np.float32)
        ofr = {'components': oc, 'events': oev, 'frame_xri': ofx, 'xri_mapping': xri_mapping_from_events(oev, oc)}
        ic['optical_correct'] = iface_frame_check(ofr)
        ic['optical_correct_mapping'] = ic['optical_correct']['derived_mapping']
        drop = dict(ofr, frame_xri=np.concatenate([T_('E1'), T_('E2'), ofx[6:9]]).astype(np.float32))
        ic['optical_LOW_tag_dropped'] = iface_frame_check(drop)
        emit_in = dict(ofr, frame_xri=np.concatenate([T_('E1') + T_('EMIT'), ofx[3:9]]).astype(np.float32))
        ic['EMIT_in_E1_slot'] = iface_frame_check(emit_in)
        bad_decl = dict(ofr, xri_mapping={**ofr['xri_mapping'], 'OPT1_FIX_R': 'HIGH'})
        ic['wrong_declared_mapping'] = iface_frame_check(bad_decl)
        ic['undeterminable_class'] = iface_frame_check(dict(ofr, events={**oev, 'OPT1_FIX_R': '>=2'}))
        lc = {k: g.random((Hh, Ww, 3)).astype(np.float32) for k in ('EMIT', 'E1', 'E2', 'HIGH_native', 'HIGH_single', 'HIGH_tail')}
        lev = {'EMIT': 0, 'E1': 1, 'E2': 2, 'HIGH_native': '>=3', 'HIGH_single': 3, 'HIGH_tail': '>=4'}
        lfx = np.concatenate([lc['E1'].transpose(2, 0, 1), lc['E2'].transpose(2, 0, 1),
                              (lc['HIGH_single'] + lc['HIGH_tail']).transpose(2, 0, 1)]).astype(np.float32)
        ic['lr3_parity_alternative'] = iface_frame_check({'components': lc, 'events': lev, 'frame_xri': lfx})
        bu['iface_check_cases'] = {k: (v if not isinstance(v, dict) or 'ok' not in v else {kk: vv for kk, vv in v.items() if kk != 'derived_mapping'})
                                   for k, v in ic.items()}
        CK['U_iface_check_discriminates'] = bool(ic['optical_correct']['ok'] and not ic['optical_LOW_tag_dropped']['ok'] and not ic['EMIT_in_E1_slot']['ok']
                                                 and not ic['wrong_declared_mapping']['ok'] and not ic['undeterminable_class']['ok']
                                                 and ic['lr3_parity_alternative']['ok'] and ic['optical_correct_mapping']['OPT1_FIX_R'] == 'E2'
                                                 and ic['optical_correct_mapping']['OPT1_FIX_TT'] == 'HIGH')
        lanes = {k: g.random((16, Hh, Ww)).astype(np.float32) for k in LANE_NAMES_BASE + LANE_NAMES_EDIR}
        lanes['ok'] = (g.random((16, Hh, Ww)) > 0.1).astype(np.float32)
        keys = np.where(lanes['ok'] > 0, g.integers(0, 5, (16, Hh, Ww)), -1).astype(np.int32)
        cam = {'name': 'SYN', 'origin': [0.0, 1.0, 3.0], 'target': [0.0, 0.5, 0.0], 'up': [0, 1, 0], 'fov_deg': 46.0}
        meta = {'label': 'synthetic bundle (selftest)', 'scene': 'SYN', 'camera': cam, 'spp': 4, 'sd': 7 * LAUNCH_MUL, 'res': [Ww, Hh], 'nsub': 4,
                'revision': {'geometry': 'syn', 'source': 'syn', 'transport': 'synthetic', 'h2_state': 'none', 'optical': 'none', 'camera': 'syn',
                             'resolution': [Ww, Hh]}}
        pj = write_bundle(root / 'syn', frame, lanes, keys, meta)
        bd = read_bundle(pj)
        rt_ok = all(np.array_equal(bd['frame']['components'][k], comps[k]) for k in comps) and np.array_equal(bd['frame']['frame_xri'], fx) \
            and all(np.array_equal(bd['lanes'][k], lanes[k]) for k in lanes) and np.array_equal(bd['keys'], keys)
        bu['synthetic_round_trip_bitwise'] = bool(rt_ok and bd['frame'].get('xri_mapping') == frame['xri_mapping'])
        bu['synthetic_iface_check'] = iface_frame_check(bd['frame'])
        pj2 = write_bundle(root / 'syn_again', frame, lanes, keys, meta)
        bu['deterministic_npz_bytes'] = (file_sha256(pj.with_suffix('.npz')) == file_sha256(pj2.with_suffix('.npz')))
        try:
            write_bundle(root / 'syn', frame, lanes, keys, meta)
            bu['overwrite_refused'] = False
        except FileExistsError:
            bu['overwrite_refused'] = True
        # tamper: one byte of the npz; an edited json record
        import shutil
        t1 = root / 'tamper_npz'
        t1.mkdir()
        shutil.copy(pj, t1 / pj.name); shutil.copy(pj.with_suffix('.npz'), t1 / pj.with_suffix('.npz').name)
        bb = bytearray((t1 / pj.with_suffix('.npz').name).read_bytes()); bb[-100] ^= 1
        (t1 / pj.with_suffix('.npz').name).write_bytes(bytes(bb))
        try:
            read_bundle(t1 / pj.name)
            bu['tampered_npz_refused'] = False
        except BundleIntegrityError:
            bu['tampered_npz_refused'] = True
        t2 = root / 'tamper_json'
        t2.mkdir()
        shutil.copy(pj.with_suffix('.npz'), t2 / pj.with_suffix('.npz').name)
        rec = json.loads(pj.read_text(encoding='utf-8')); rec['meta']['spp'] = 8
        (t2 / pj.name).write_text(json.dumps(rec, indent=1), encoding='utf-8', newline='\n')
        try:
            read_bundle(t2 / pj.name)
            bu['edited_json_refused'] = False
        except BundleIntegrityError:
            bu['edited_json_refused'] = True
        # synthetic bundle through the pipeline (U / G; T refused: no R1' lanes); cross binding required
        rS = H['BundleRenderer132'](bd, ckpt_scene='lr3')
        plS = H['ReconPipeline132'](rS)
        try:
            plS.set_mode('U', 0)
            bu['synthetic_cross_binding_refused_without_flag'] = False
        except H['CrossBindingRequired']:
            bu['synthetic_cross_binding_refused_without_flag'] = True
        plS2 = H['ReconPipeline132'](rS, cross_binding=True)
        r_raw = plS2.render132(cam, 4, 7 * LAUNCH_MUL)
        bu['synthetic_RAW_eq_bundle'] = bool(torch.equal(r_raw['LOW'], torch.from_numpy(fx[0:3] + fx[3:6]).to(DEV))
                                             and torch.equal(r_raw['HIGH'], torch.from_numpy(fx[6:9]).to(DEV))
                                             and torch.equal(r_raw['EMIT'], torch.from_numpy(np.ascontiguousarray(comps['EMIT'].transpose(2, 0, 1))).to(DEV)))
        for m_ in ('U', 'G'):
            plS2.set_mode(m_, 0)
            r = plS2.render132(cam, 4, 7 * LAUNCH_MUL)
            bu[f'synthetic_{m_}'] = {'binding': r['binding']['status'], 'finite': bool(torch.isfinite(r['TOTAL']).all())}
        try:
            plS2.set_mode('T', 0)
            plS2.render(cam, 4, 7 * LAUNCH_MUL)
            bu['synthetic_T_without_R1_refused'] = False
        except ValueError:
            bu['synthetic_T_without_R1_refused'] = True
        plS2.release()
        # a bundle whose frame violates the slot mapping, or has no EMIT, is refused by the consumer
        pjb = write_bundle(root / 'bad_dropped_opt', {**drop, 'provenance': [], 'note': 'optical LOW tag dropped (selftest)'}, lanes, keys, meta)
        try:
            H['BundleRenderer132'](pjb)
            bu['bundle_bad_mapping_refused'] = False
        except BundleIntegrityError:
            bu['bundle_bad_mapping_refused'] = True
        ne = {k: v for k, v in comps.items() if k != 'EMIT'}
        ne_ev = {k: v for k, v in ev_syn.items() if k != 'EMIT'}
        pjn = write_bundle(root / 'bad_no_emit', {'components': ne, 'events': ne_ev, 'frame_xri': fx, 'provenance': [], 'note': 'no EMIT (selftest)'},
                           lanes, keys, meta)
        try:
            H['BundleRenderer132'](pjn)
            bu['bundle_without_EMIT_refused'] = False
        except BundleIntegrityError:
            bu['bundle_without_EMIT_refused'] = True
        CK['U_bundle_contract_refusals'] = bool(bu['bundle_bad_mapping_refused'] and bu['bundle_without_EMIT_refused'])
        CK['U_bundle_round_trip_bitwise'] = bu['synthetic_round_trip_bitwise']
        CK['U_bundle_integrity_refusals'] = bool(bu['tampered_npz_refused'] and bu['edited_json_refused'] and bu['overwrite_refused'])
        CK['U_bundle_pipeline_cross_binding'] = bool(bu['synthetic_cross_binding_refused_without_flag'] and bu['synthetic_RAW_eq_bundle']
                                                     and all(bu[f'synthetic_{m_}']['binding'] == 'cross_binding' and bu[f'synthetic_{m_}']['finite'] for m_ in 'UG')
                                                     and bu['synthetic_T_without_R1_refused'])
        # D01 bundle from the legacy process (d01_guides132.py --selftest), consumed as a labelled out-of-scene diagnostic
        if d01_bundle is not None and Path(d01_bundle).exists():
            bd1 = read_bundle(d01_bundle)
            m = bd1['record']['meta']
            rD = H['BundleRenderer132'](bd1, ckpt_scene='lr3')
            d1 = {'bundle': str(d01_bundle), 'label': m.get('label'), 'scene': m.get('scene'), 'res': m['res'], 'verified': True,
                  'iface_check': {k: v for k, v in rD.iface.items()}, 'declared_xri_mapping': bd1['frame'].get('xri_mapping'),
                  'producer': m.get('producer'), 'guide_conventions': m.get('guide_conventions')}
            plD = H['ReconPipeline132'](rD)
            try:
                plD.set_mode('U', 0)
                d1['refused_without_flag'] = False
            except H['CrossBindingRequired']:
                d1['refused_without_flag'] = True
            plD2 = H['ReconPipeline132'](rD, cross_binding=True)
            camD = m['camera']
            r = plD2.render132(camD, m['spp'], m['sd'])
            d1['RAW'] = {'LOW_mean': float(r['LOW'].mean()), 'HIGH_mean': float(r['HIGH'].mean()), 'EMIT_mean': float(r['EMIT'].mean())}
            emit_ref = torch.from_numpy(np.ascontiguousarray(bd1['frame']['components']['EMIT'].transpose(2, 0, 1))).to(DEV)
            for m_ in ('U', 'G'):
                plD2.set_mode(m_, 0)
                r = plD2.render132(camD, m['spp'], m['sd'])
                d1[m_] = {'binding': r['binding']['status'], 'label': r['binding']['label'], 'finite': bool(torch.isfinite(r['TOTAL']).all()),
                          'LOW_mean': float(r['LOW'].mean()), 'HIGH_mean': float(r['HIGH'].mean()), 'EMIT_mean': float(r['EMIT'].mean()),
                          'EMIT_unreconstructed_bitwise': bool(torch.equal(r['EMIT'], emit_ref)),
                          'TOTAL_eq_LOW_HIGH_EMIT': bool(torch.equal(r['TOTAL'], r['LOW'] + r['HIGH'] + r['EMIT']))}
            g_ = plD2.cache[('edir',)][1]
            d1['guide_stats'] = {'valid_frac_mean': float(g_['valid_frac'].mean()), 'edir_field_shape': list(g_['x']['feat'].shape) if isinstance(g_.get('x'), dict) and 'feat' in g_['x'] else None}
            plD2.release()
            bu['d01_bundle'] = d1
            CK['U_d01_bundle_consumed_labelled'] = bool(d1['refused_without_flag'] and all(d1[m_]['binding'] == 'cross_binding' and d1[m_]['finite'] for m_ in 'UG')
                                                        and d1['iface_check']['ok'] and d1['declared_xri_mapping'] is not None)
            CK['plumbing_U_d01_EMIT_passed_through_and_TOTAL'] = all(d1[m_]['EMIT_unreconstructed_bitwise'] and d1[m_]['TOTAL_eq_LOW_HIGH_EMIT'] and d1[m_]['EMIT_mean'] > 0 for m_ in 'UG')
        else:
            bu['d01_bundle'] = {'status': 'not provided (run d01_guides132.py --selftest on the legacy stack first)', 'path': str(d01_bundle)}
        res['bundles'] = bu
        res['info']['phase_U_seconds'] = time.perf_counter() - t0
        save(); log('U', {k: v for k, v in CK.items() if k.startswith('U_')})

    torch.load = _torch_load
    res['info']['mem_end'] = devmem()
    res['part_checks_pass'] = all(bool(v) for v in CK.values())
    save()
    return merged, res['part_checks_pass']


SELFTEST_PARTS = (('A,L,U', '4.0'), ('R', '4.0'), ('C', '3.25'))


def run_selftest_driver(out_json, d01_bundle, raw_blocks, timeout_s=900):
    """Three child processes on the new stack (memory: the group A runtime and the functional H2 apply are never resident together):
    phases A, Q1, L, U (in-process group A vs B smoke (NOT evidence, see the phase A label), binding content, EMIT, R1' scalar
    qualification, lifecycle, bundles), then R (RAW-overhead smoke with its own group A runtime), then C (functional H2, R1'
    qualification (ii) on the exact chart measure and real lanes, cross binding). Each child merges its part into out_json.
    all_checks_pass = merged checks all true AND every child returned 0 AND every part is recorded (the caller exits nonzero
    otherwise)."""
    import subprocess
    out_json = Path(out_json)
    if out_json.exists():
        out_json.unlink()                    # this work package's own selftest record (rewritten by every selftest run)
    py = sys.executable
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    rc = {}
    scr = OUT_DEV / 'xri_132_scratch'                # this work package's own scratch (cross-process table comparison)
    if scr.exists():
        import shutil
        shutil.rmtree(scr)
    for phases, mem in SELFTEST_PARTS:
        t0 = time.perf_counter()
        try:
            r = subprocess.run([py, str(Path(__file__).resolve()), '--selftest-child', '--phases', phases, '--out', str(out_json),
                                '--d01-bundle', str(d01_bundle), '--raw-blocks', str(raw_blocks), '--mem-gb', mem], env=env, timeout=timeout_s)
            code = r.returncode
        except subprocess.TimeoutExpired:
            code = 'timeout'
        rc[phases] = {'returncode': code, 'seconds': time.perf_counter() - t0, 'torch_cap_gib': float(mem), 'timeout_s': timeout_s}
    if out_json.exists():
        m = json.loads(out_json.read_text(encoding='utf-8'))
    else:
        m = {'schema': 'xri_132_selftest', 'parts': {}, 'checks': {}, 'all_checks_pass': False, 'error': 'no child wrote the record'}
    want = {'+'.join(sorted(p.split(','))) for p, _ in SELFTEST_PARTS}
    m['driver'] = rc
    m['driver_parts_missing'] = sorted(want - set(m.get('parts', {})))
    m['checks_all_true'] = bool(m.get('checks')) and all(bool(v) for v in m['checks'].values())
    m['children_all_returncode_0'] = all(v['returncode'] == 0 for v in rc.values())
    m['all_checks_pass'] = bool(m['checks_all_true'] and m['children_all_returncode_0'] and not m['driver_parts_missing'])
    m['n_checks'] = len(m.get('checks', {}))
    out_json.write_text(json.dumps(m, indent=1, default=_jd), encoding='utf-8', newline='\n')
    return m


# ======================================================================================================================= Stage B
# Group A (historical rtlr3_r117 through recon_xri, unchanged) vs group B (integrated LR3Renderer132 + ReconPipeline132 /
# ResearchPipeline132 with the group A native table) in SEPARATE processes (opening rtlr3_r117 and lr3_132.LR3Backend in one process
# makes E1 / E2 depend on call history, rel L1 up to 4.7e-5, cause not isolated). Step A (and the reproducibility control A2) opens
# the historical renderer ALONE (no WL132 module imported); step B opens the integrated renderer ALONE (rtlr3_r117.Runtime and
# recon_xri.open_renderer guarded to raise); each writes hashed npz outputs + a manifest; a third step (numpy only) compares them.
# Workload = the WL118A LR3 configuration: 640 x 360, view LG01 (WL118A replay, views_r116), spp 1 and 4 (WL118A N3 RAW: spp 1, 4;
# replay: 4; T1 RAW-overhead: 1), WL117 eval fresh seeds (eval_r117.fresh_seed) with the replay launch rule
# common_r117.launch_seed_splitmix(seed, 0), replicates 0..7, realization 0. Primary (protocol B5): RAW (frame9 + public LOW / HIGH),
# U / G / T reconstructions and their guides, bitwise (guide keys: bijective relabelling, they are registry ids of two scene loads).
# D (research control) is compared and reported separately.
GAB_SCHEMA = 'wl132-xri-groupAB-1'
GAB_DEFAULT = {'views': ['LG01'], 'spp': [1, 4], 'reps': 8, 'realizations': [0], 'res': [640, 360]}
GAB_PRIMARY = ('RAW', 'U', 'G', 'T')
GAB_RESEARCH = ('D',)
# Acceptance-rule changes made during development (disclosed; dev stage, before any Stage B freeze). Both were made AFTER the failing
# dev run results/int132/dev/xri_132_groupAB_dev_r2 (groupAB_result.json 2026-12-14 22:04, pass False), which is superseded.
GAB_CRITERIA_HISTORY = [
    {'rule': 'A vs A2 control', 'before': 'every A vs A2 array and guide bitwise (gab_compare_pair(A, A2) pass flags)',
     'after': 'table-INDEPENDENT outputs bitwise (frame9 E1 / E2, RAW_LOW, U / G guides with bijective keys); the native table and '
              'the table-dependent outputs (HIGH, T / D guides, reconstructions) are reported with their differences (non-gating)',
     'cause': 'measured in dev_r2: the historical rtlr3_r117 native table is not bitwise reproducible across processes (rel L1 9.1e-8, '
              'within the WL117 1.3e-7 tolerance; max_rel_floor 3.7e-5), so every table-dependent output differs between A and A2. '
              'Group B consumes the group A table (sha256-verified), so A / B bitwise does not depend on table reproducibility',
     'post_hoc': True},
    {'rule': 'process isolation (A_no_ecro_int132_module)', 'before': 'no module whose file lies in experiments/ecro_int132',
     'after': 'same, excluding __main__ / __mp_main__ (this script as the child entry point), plus lr3_132_imported and '
              'xri_heavy_initialised False',
     'cause': 'dev_r2 failed because the child entry point itself (xri_132.py running only its stdlib / numpy section; lr3_132 not '
              'imported, heavy stack not initialised, recorded False in the same manifests) was listed as __main__ / __mp_main__. A '
              'comparator defect, not a group A contamination; dev_r2 groupAB_compare.json (22:06) is the re-comparison of the same '
              'manifests with the corrected rule',
     'post_hoc': True}]


def _gab_torch(torch, mem_gb):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(min(1.0, mem_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    return {'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32, 'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
            'cudnn_benchmark': torch.backends.cudnn.benchmark, 'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(), 'memory_cap_gib': mem_gb,
            'device': torch.cuda.get_device_name(0), 'torch': torch.__version__}


def _gab_modules():
    out = {}
    for n, mod in sorted(sys.modules.items()):
        f = getattr(mod, '__file__', None)
        if f and 'ecro' in str(f).lower():
            try:
                out[n] = str(Path(f).resolve().relative_to(REPO)).replace('\\', '/')
            except ValueError:
                out[n] = str(f)
    return out


def _gab_write(path, arrays):
    _write_npz_deterministic(path, arrays)
    return {'file': Path(path).name, 'file_sha256': file_sha256(path),
            'arrays': {k: {'sha256': array_sha256(v), 'shape': list(np.shape(v)), 'dtype': str(np.asarray(v).dtype)} for k, v in arrays.items()}}


def _gab_child(group, out_dir, cfg, mem_gb):
    """One group in this process alone. group 'A' / 'A2' (historical) or 'B' (integrated; reads A's manifest + table)."""
    t_start = time.perf_counter()
    root = Path(out_dir)
    gdir = root / group
    if (gdir / 'manifest.json').exists():
        raise FileExistsError(f'{gdir} already holds a manifest (never overwritten)')
    gdir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('RESTGI_RECON_STORE', STORE_DEFAULT)
    man = {'schema': GAB_SCHEMA, 'group': group, 'pid': os.getpid(), 'date': time.strftime('%Y-%m-%d %H:%M:%S'), 'ok': False}
    res = tuple(cfg['res'])
    if group in ('A', 'A2'):
        sys.path.insert(0, str(EXP / 'ecro_recon_xri'))
        import recon_xri as XR                    # unchanged; imports no Mitsuba
        import torch
        man['torch_flags'] = _gab_torch(torch, mem_gb)
        rt = XR.open_renderer('lr3', res=res)     # rtlr3_r117.Runtime (rt117_lr3 selects Mitsuba 3.9.1 first)
        import common_r117 as C17
        import eval_r117 as EV
        import views_r116 as VW
        import rtlr3_r117 as RT
        V = VW.load('lr3')
        cams = {tag: V[tag]['cam'] for tag in cfg['views']}
        items = [{'view': tag, 'spp': int(spp), 'rep': r, 'fresh_seed': int(EV.fresh_seed('lr3', V[tag]['index'], int(spp), r)),
                  'view_index': int(V[tag]['index'])} for tag in cfg['views'] for spp in cfg['spp'] for r in range(int(cfg['reps']))]
        for it in items:
            it['sd'] = int(C17.launch_seed_splitmix(it['fresh_seed'], 0))
        Lr = rt.lr.L
        if not (type(Lr).__name__ == 'SceneLights' and int(getattr(Lr, 'm', -1)) == 64):
            raise RuntimeError('historical runtime is not on SceneLights(64)')
        Bn = rt.lr.B.detach().float().contiguous().cpu().numpy()
        tab = _gab_write(gdir / 'native_table.npz', {'B': Bn})
        man['native_table'] = {**tab, 'array_sha256': tab['arrays']['B']['sha256'], 'ckpt': str(RT.CKPT), 'ckpt_sha256': file_sha256(RT.CKPT),
                               'source': {'kind': 'scene', 'm': 64}, 'pid': os.getpid(), 'producer': 'rtlr3_r117.Runtime (rt117_lr3 B3 + gen117)'}
        pl, rp = XR.ReconPipeline(rt), XR.ResearchPipeline(rt)
        frame = rt.frame
        man['renderer'] = {'class': f'{type(rt).__module__}.{type(rt).__name__}', 'revision': list(rt.revision)}
        man['lr3_132_imported'] = 'lr3_132' in sys.modules
        man['xri_heavy_initialised'] = bool(_H)
        binding_of = lambda p_: {'status': 'historical_adapter_native_snapshot'}  # noqa: E731
    elif group == 'B':
        manA = json.loads((root / 'A' / 'manifest.json').read_text(encoding='utf-8'))
        if not manA.get('ok'):
            raise RuntimeError('group A manifest is not ok')
        H = _init_heavy()
        M = H['_mods']
        torch, L132, RT, XR = M['torch'], M['L132'], M['RT'], M['XR']
        man['torch_flags'] = _gab_torch(torch, mem_gb)
        opened = {'rtlr3_runtime': 0}

        def _refuse(*a, **k):
            opened['rtlr3_runtime'] += 1
            raise RuntimeError('group B process must not open the historical rtlr3_r117 renderer (separate-process Stage B harness)')
        RT.Runtime.__init__ = _refuse
        XR.open_renderer = _refuse
        cams = manA['cams']
        items = [dict(it) for it in manA['items']]
        be = L132.LR3Backend({'res': res})
        rB = H['LR3Renderer132'](be, res)
        man['native_table_install'] = rB.set_native_from_groupA_record(root / 'A' / manA['native_table']['file'], manA['native_table'])
        man['transport_binding'] = rB.transport_binding()
        pl, rp = H['ReconPipeline132'](rB), H['ResearchPipeline132'](rB)
        frame = rB.frame
        man['renderer'] = {'class': 'xri_132.LR3Renderer132 (lr3_132.LR3Backend)', 'backend_N': be.N, 'geo_identity': be.geo_identity}
        binding_of = lambda p_: dict(p_.binding or {})  # noqa: E731
    else:
        raise ValueError(group)
    man['cfg'] = cfg
    man['cams'] = cams
    man['items'] = items
    import pipe_r117 as PP
    store = {(it['view'], it['spp'], it['rep']): {} for it in items}
    emit = {}
    guides, bind = [], {}
    t_loop = time.perf_counter()
    for tag in cfg['views']:
        cam = cams[tag]
        its = [it for it in items if it['view'] == tag]
        for mode in GAB_PRIMARY + GAB_RESEARCH:
            p_ = rp if mode == 'D' else pl
            for k in ([0] if mode == 'RAW' else cfg['realizations']):
                p_.set_mode(mode, k)
                name = 'RAW' if mode == 'RAW' else f'{mode}{k}'
                for it in its:
                    key = (it['view'], it['spp'], it['rep'])
                    if mode == 'RAW':
                        f9 = frame(cam, it['spp'], it['sd'])
                        store[key]['frame9'] = f9.detach().float().contiguous().cpu().numpy()
                        if group == 'B':
                            it['B_launch_path'] = rB.last['launch_path']
                            if 'EMIT' in rB.last['components']:
                                emit[key] = np.ascontiguousarray(rB.last['components']['EMIT'].transpose(2, 0, 1))
                    lo, hi = p_.render(cam, it['spp'], it['sd'])
                    store[key][f'{name}_LOW'] = lo.detach().float().contiguous().cpu().numpy()
                    store[key][f'{name}_HIGH'] = hi.detach().float().contiguous().cpu().numpy()
                if mode != 'RAW':
                    slot = ('U',) if mode == 'U' else PP.XN[mode]
                    g = p_.cache[slot][1]
                    flat = {}

                    def _fl(d, pre=''):
                        for kk, vv in d.items():
                            if isinstance(vv, dict):
                                _fl(vv, pre + 'x_')
                            else:
                                flat[pre + kk] = np.ascontiguousarray(vv.detach().cpu().numpy() if hasattr(vv, 'detach') else np.asarray(vv))
                    _fl(g)
                    rec = _gab_write(gdir / f'guides_{tag}_{name}.npz', flat)
                    guides.append({'view': tag, 'mode': mode, 'k': k, 'name': name, **rec})
                    bind[f'{tag}|{name}'] = binding_of(p_)
                p_.set_mode('RAW')
        pl.release(); rp.release()
    man['loop_seconds'] = time.perf_counter() - t_loop
    man['bindings'] = bind
    man['guides'] = guides
    for it in items:
        key = (it['view'], it['spp'], it['rep'])
        rec = _gab_write(gdir / f"{it['view']}_spp{it['spp']}_r{it['rep']}.npz", store[key])
        it.update(rec)
        arr = store[key]
        it['self_consistency_RAW_public_eq_frame9_sums'] = bool(np.array_equal(arr['RAW_LOW'], arr['frame9'][0:3] + arr['frame9'][3:6])
                                                                and np.array_equal(arr['RAW_HIGH'], arr['frame9'][6:9]))
        if key in emit:
            it['EMIT_sha256'] = array_sha256(emit[key])
            it['EMIT_mean'] = float(emit[key].mean())
    man['items'] = items
    if group == 'B':
        man['rtlr3_runtime_open_attempts'] = opened['rtlr3_runtime']
    man['modules_ecro'] = _gab_modules()
    man['modules_ecro_int132'] = sorted(n for n, f in man['modules_ecro'].items() if 'ecro_int132' in f and n not in ('__main__', '__mp_main__'))
    man['driver_script'] = str(Path(__file__).resolve())       # this file as __main__: only its stdlib / numpy section runs in group A
    man['versions'] = {'python': sys.version.split()[0], 'numpy': np.__version__}
    try:
        import mitsuba as _mi
        import drjit as _dr
        man['versions'].update(mitsuba=_mi.__version__, drjit=_dr.__version__, mitsuba_file=str(_mi.__file__))
    except Exception as e:                                  # noqa: BLE001
        man['versions']['mitsuba_error'] = repr(e)
    man['code_sha256'] = {k: file_sha256(p) for k, p in {
        'xri_132': HERE / 'xri_132.py', 'lr3_132': HERE / 'lr3_132.py', 'core132': HERE / 'core132.py',
        'recon_xri': EXP / 'ecro_recon_xri' / 'recon_xri.py', 'pipe_r117': EXP / 'ecro_rep117' / 'pipe_r117.py',
        'rtlr3_r117': EXP / 'ecro_rep117' / 'rtlr3_r117.py'}.items()}
    man['store'] = os.environ.get('RESTGI_RECON_STORE')
    man['seconds'] = time.perf_counter() - t_start
    man['ok'] = True
    (gdir / 'manifest.json').write_text(json.dumps(man, indent=1, default=_jd), encoding='utf-8', newline='\n')
    return man


def _gab_stat(a, b):
    a64, b64 = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = np.abs(a64 - b64)
    sb = float(np.abs(b64).sum())
    return {'bitwise': bool(np.array_equal(np.asarray(a), np.asarray(b)) and np.asarray(a).dtype == np.asarray(b).dtype),
            'max_abs': float(d.max()) if d.size else 0.0, 'rel_l1': float(d.sum() / sb) if sb > 0 else float(d.max() if d.size else 0.0),
            'n_differ': int((np.asarray(a) != np.asarray(b)).sum())}


def _gab_keys_cmp(ka, kb):
    ma, mb = ka >= 0, kb >= 0
    both = ma & mb
    pairs = np.unique(np.stack([ka[both], kb[both]], 1), axis=0) if both.any() else np.zeros((0, 2), np.int64)
    bij = bool(np.array_equal(ma, mb) and len(np.unique(pairs[:, 0])) == len(pairs) == len(np.unique(pairs[:, 1])))
    return {'bitwise': bool(np.array_equal(ka, kb)), 'miss_mask_equal': bool(np.array_equal(ma, mb)), 'bijective_relabel': bij,
            'n_ids': int(len(pairs))}


def _gab_load(gdir, rec, verify=True):
    p = Path(gdir) / rec['file']
    if verify and file_sha256(p) != rec['file_sha256']:
        raise BundleIntegrityError(f'{p}: file sha256 differs from its manifest')
    with np.load(p, allow_pickle=False) as z:
        return {k: np.ascontiguousarray(z[k]) for k in z.files}


def gab_compare_pair(root, ga, gb):
    """Compare two group outputs (numpy only). Arrays: sha256 equality (recomputed from the loaded arrays after file verification)
    plus np.array_equal; stats where they differ. Guides: non-key arrays bitwise; keys bijective relabel."""
    root = Path(root)
    mA = json.loads((root / ga / 'manifest.json').read_text(encoding='utf-8'))
    mB = json.loads((root / gb / 'manifest.json').read_text(encoding='utf-8'))
    out = {'groups': [ga, gb], 'manifests_ok': bool(mA.get('ok') and mB.get('ok')), 'items': {}, 'guides': {}}
    iA = {(it['view'], it['spp'], it['rep']): it for it in mA['items']}
    iB = {(it['view'], it['spp'], it['rep']): it for it in mB['items']}
    pre = {'same_item_set': sorted(iA) == sorted(iB), 'same_launch_states': all(iA[k]['sd'] == iB[k]['sd'] for k in iA if k in iB),
           'same_cams': mA['cams'] == mB['cams']}
    if gb == 'B':
        pre['label'] = ('PLUMBING (true by construction): group B copies items, launch states and cams from group A\'s manifest. '
                        'Preconditions of the pass flag, not evidence (the aggregation controls show that they gate it)')
    out['preconditions'] = pre
    prim, res_ = [], []
    for key in sorted(set(iA) & set(iB)):
        a = _gab_load(root / ga, iA[key]); b = _gab_load(root / gb, iB[key])
        rec = {'names_equal': sorted(a) == sorted(b), 'sd': iA[key]['sd']}
        for nm in sorted(set(a) & set(b)):
            st = _gab_stat(b[nm], a[nm])
            st['sha256_equal'] = array_sha256(a[nm]) == array_sha256(b[nm])
            st['manifest_sha256_equal'] = iA[key]['arrays'][nm]['sha256'] == iB[key]['arrays'][nm]['sha256']
            rec[nm] = st
            ok = bool(st['bitwise'] and st['sha256_equal'] and st['manifest_sha256_equal'])
            (res_ if nm.startswith('D') else prim).append(ok)
        if not rec['names_equal']:
            prim.append(False)
        out['items'][f'{key[0]}|spp{key[1]}|r{key[2]}'] = rec
    gA = {g['name'] + '|' + g['view']: g for g in mA['guides']}
    gB = {g['name'] + '|' + g['view']: g for g in mB['guides']}
    out['same_guide_set'] = sorted(gA) == sorted(gB)
    gprim, gres = [], []
    for key in sorted(set(gA) & set(gB)):
        a = _gab_load(root / ga, gA[key]); b = _gab_load(root / gb, gB[key])
        rec = {'names_equal': sorted(a) == sorted(b)}
        for nm in sorted(set(a) & set(b)):
            rec[nm] = _gab_keys_cmp(a[nm], b[nm]) if nm == 'keys' else _gab_stat(b[nm], a[nm])
        nonkey = all(v['bitwise'] for k, v in rec.items() if isinstance(v, dict) and k != 'keys') and rec['names_equal']
        rec['all_non_key_bitwise'] = bool(nonkey)
        rec['keys_ok'] = bool(rec.get('keys', {}).get('bijective_relabel', False))
        (gres if key.startswith('D') else gprim).append(bool(nonkey and rec['keys_ok']))
        out['guides'][key] = rec
    out['primary_arrays_bitwise'] = bool(prim) and all(prim)
    out['primary_guides_ok'] = bool(gprim) and all(gprim)
    out['research_D_arrays_bitwise'] = bool(res_) and all(res_)
    out['research_D_guides_ok'] = bool(gres) and all(gres)
    out['n_primary_arrays'] = len(prim); out['n_research_arrays'] = len(res_)
    out['n_primary_arrays_differ'] = int(sum(1 for x in prim if not x)); out['n_research_arrays_differ'] = int(sum(1 for x in res_ if not x))
    base = bool(out['manifests_ok'] and pre['same_item_set'] and pre['same_launch_states'] and pre['same_cams'] and out['same_guide_set'])
    out['pass_primary_RAW_U_G_T'] = bool(base and out['primary_arrays_bitwise'] and out['primary_guides_ok'])
    out['pass_research_D'] = bool(base and out['research_D_arrays_bitwise'] and out['research_D_guides_ok'])
    return out


def gab_negative_controls(root, group='A'):
    """The comparator must detect: (1) two replicates (different launch states) of the same view / spp (RAW frame9 and T0 output);
    (2) a one-ulp change of one element; (3) a guide-key map that merges two ids (not bijective)."""
    root = Path(root)
    m = json.loads((root / group / 'manifest.json').read_text(encoding='utf-8'))
    its = sorted(m['items'], key=lambda it: (it['view'], it['spp'], it['rep']))
    a0 = next(it for it in its if it['rep'] == 0)
    a1 = next(it for it in its if it['view'] == a0['view'] and it['spp'] == a0['spp'] and it['rep'] == 1)
    A0 = _gab_load(root / group, a0); A1 = _gab_load(root / group, a1)
    nc = {}
    nc['replicates_frame9_detected'] = not _gab_stat(A1['frame9'], A0['frame9'])['bitwise']
    nc['replicates_T0_detected'] = not _gab_stat(A1['T0_HIGH'], A0['T0_HIGH'])['bitwise'] if 'T0_HIGH' in A0 else None
    x = A0['RAW_HIGH'].copy()
    j = int(np.argmax(x.reshape(-1)))
    x.reshape(-1)[j] = np.nextafter(x.reshape(-1)[j], np.float32(np.inf))
    st = _gab_stat(x, A0['RAW_HIGH'])
    nc['one_ulp_detected'] = bool((not st['bitwise']) and st['n_differ'] == 1 and array_sha256(x) != array_sha256(A0['RAW_HIGH']))
    g = next(gg for gg in m['guides'] if gg['mode'] == 'U')
    k = _gab_load(root / group, g)['keys']
    ids = np.unique(k[k >= 0])
    k2 = k.copy()
    if ids.size >= 2:
        k2[k == ids[1]] = ids[0]
    nc['merged_keys_detected'] = (not _gab_keys_cmp(k, k2)['bijective_relabel']) if ids.size >= 2 else None
    k3 = np.where(k >= 0, k ^ 0x5A5A, k).astype(k.dtype)            # bijective relabel of the non-negative ids (sign bit untouched)
    nc['relabel_accepted'] = _gab_keys_cmp(k, k3)['bijective_relabel'] and not _gab_keys_cmp(k, k3)['bitwise']
    nc['ok'] = all(v is True for v in nc.values())
    return nc


def gab_negative_controls_pair(root, group='A'):
    """Aggregation-level comparator controls: gab_compare_pair itself on a reduced copy of `group` (one item, every guide) as the
    reference REF against written variants (each a group folder with its own manifest and correct per-array sha256, so a difference
    must be found by the array comparison, not by a stale manifest hash). Every variant except `clean_relabel` must flip the
    expected pass flag (primary RAW / U / G / T or research D, i.e. the D-prefix routing). The folder is deleted afterwards."""
    import shutil
    root = Path(root)
    src = root / group
    m = json.loads((src / 'manifest.json').read_text(encoding='utf-8'))
    ncr = root / '_comparator_nc_pair'
    if ncr.exists():
        shutil.rmtree(ncr)
    it0 = sorted(m['items'], key=lambda it: (it['view'], it['spp'], it['rep']))[0]
    A0 = _gab_load(src, it0)
    G0 = {g['name']: (g, _gab_load(src, g)) for g in m['guides'] if g['view'] == it0['view']}
    prim_arr = next(k for k in sorted(A0) if k[0] in 'UGT' and k.endswith('_HIGH'))
    res_arr = next(k for k in sorted(A0) if k.startswith('D'))
    gU = next(n for n in sorted(G0) if n.startswith('U')); gT = next(n for n in sorted(G0) if n.startswith('T'))
    gD = next(n for n in sorted(G0) if n.startswith('D'))

    def ulp(a):
        a = np.array(a, copy=True)
        j = int(np.argmax(np.abs(a.reshape(-1))))
        a.reshape(-1)[j] = np.nextafter(a.reshape(-1)[j], np.asarray(np.inf, a.dtype))
        return a

    def gulp(g):
        g = dict(g)
        nm = next(k for k in sorted(g) if k != 'keys' and np.issubdtype(g[k].dtype, np.floating) and g[k].size > 0)
        g[nm] = ulp(g[nm])
        return g

    def merge_keys(g):
        g = dict(g); k = g['keys'].copy(); ids = np.unique(k[k >= 0])
        k[k == ids[1]] = ids[0]; g['keys'] = k
        return g

    def make(name, item=None, guide=None, drop=None, rename=None, sd_shift=0, relabel=True):
        d = ncr / name
        d.mkdir(parents=True)
        arr = dict(A0) if item is None else item(dict(A0))
        rec = _gab_write(d / it0['file'], arr)
        mm = {'schema': GAB_SCHEMA, 'group': name, 'ok': True, 'cams': m['cams'],
              'items': [{'view': it0['view'], 'spp': it0['spp'], 'rep': it0['rep'], 'sd': int(it0['sd']) + sd_shift, **rec}], 'guides': []}
        for gn, (g, ga) in sorted(G0.items()):
            if gn == drop:
                continue
            ga = dict(ga)
            if relabel:
                k = ga['keys']; ga['keys'] = np.where(k >= 0, k ^ 0x5A5A, k).astype(k.dtype)
            if guide is not None and guide[0] == gn:
                ga = guide[1](ga)
            nm = rename[1] if rename is not None and rename[0] == gn else gn
            grec = _gab_write(d / g['file'], ga)
            mm['guides'].append({'view': g['view'], 'mode': nm[0], 'k': g['k'], 'name': nm, **grec})
        (d / 'manifest.json').write_text(json.dumps(mm, indent=1, default=_jd), encoding='utf-8', newline='\n')

    try:
        make('REF', relabel=False)
        variants = {   # name: (make kwargs, expected pass_primary, expected pass_research_D)
            'clean_relabel': ({}, True, True),
            'ulp_primary_item_array': ({'item': lambda a: {**a, prim_arr: ulp(a[prim_arr])}}, False, True),
            'ulp_RAW_frame9': ({'item': lambda a: {**a, 'frame9': ulp(a['frame9'])}}, False, True),
            'ulp_research_D_item_array': ({'item': lambda a: {**a, res_arr: ulp(a[res_arr])}}, True, False),
            'ulp_primary_guide': ({'guide': (gU, gulp)}, False, True),
            'ulp_research_D_guide': ({'guide': (gD, gulp)}, True, False),
            'merged_primary_guide_keys': ({'guide': (gT, merge_keys)}, False, True),
            'missing_primary_guide': ({'drop': gT}, False, False),
            'renamed_primary_guide': ({'rename': (gT, 'T9')}, False, False),
            'renamed_item_array': ({'item': lambda a: {**{k: v for k, v in a.items() if k != prim_arr}, prim_arr + 'X': a[prim_arr]}}, False, True),
            'launch_state_differs': ({'sd_shift': 1}, False, False)}
        out = {'reference': f'{group}: item {it0["view"]}|spp{it0["spp"]}|r{it0["rep"]}, guides {sorted(G0)}',
               'arrays_perturbed': {'primary_item': prim_arr, 'research_item': res_arr, 'primary_guide': gU, 'research_guide': gD}}
        ok = []
        for nm, (kw, ep, er) in variants.items():
            make(nm, **kw)
            r = gab_compare_pair(ncr, 'REF', nm)
            got = (r['pass_primary_RAW_U_G_T'], r['pass_research_D'])
            out[nm] = {'pass_primary_RAW_U_G_T': got[0], 'pass_research_D': got[1], 'expected': [ep, er], 'as_expected': got == (ep, er),
                       'n_primary_arrays_differ': r['n_primary_arrays_differ'], 'n_research_arrays_differ': r['n_research_arrays_differ'],
                       'same_guide_set': r['same_guide_set'], 'preconditions': r['preconditions']}
            ok.append(got == (ep, er))
        out['n_variants'] = len(ok)
        out['ok'] = bool(ok) and all(ok)
    finally:
        shutil.rmtree(ncr, ignore_errors=True)
    return out


def gab_control_A2(root):
    """Cross-process reproducibility of the HISTORICAL group (A vs A2, both rtlr3_r117 alone in their own process). The historical
    native table itself is not bitwise reproducible across processes (measured: rt117 generator float32), so the control checks the
    table-INDEPENDENT outputs bitwise (frame9 E1 / E2 channels, public RAW LOW, U and G guides; keys bijective) and reports the table
    and the table-dependent outputs (HIGH, T / D guides, reconstructions) with their differences (WL117 table tolerance 1.3e-7 rel L1)."""
    root = Path(root)
    mA = json.loads((root / 'A' / 'manifest.json').read_text(encoding='utf-8'))
    m2 = json.loads((root / 'A2' / 'manifest.json').read_text(encoding='utf-8'))
    tA = _gab_load(root / 'A', mA['native_table'])['B']; t2 = _gab_load(root / 'A2', m2['native_table'])['B']
    a64, b64 = t2.astype(np.float64), tA.astype(np.float64)
    fl = 1e-6 * float(np.abs(b64).max())
    out = {'native_table': {**_gab_stat(t2, tA), 'max_rel_floor': float((np.abs(a64 - b64) / np.maximum(np.abs(b64), max(fl, 1e-300))).max()),
                            'wl117_table_tolerance_rel_l1': 1.3e-7}}
    out['native_table']['within_wl117_tolerance'] = bool(out['native_table']['rel_l1'] <= 1.3e-7)
    iA = {(it['view'], it['spp'], it['rep']): it for it in mA['items']}
    i2 = {(it['view'], it['spp'], it['rep']): it for it in m2['items']}
    indep, dep = [], {}
    items = {}
    for key in sorted(set(iA) & set(i2)):
        a = _gab_load(root / 'A', iA[key]); b = _gab_load(root / 'A2', i2[key])
        r = {'frame9_E1_E2': _gab_stat(b['frame9'][0:6], a['frame9'][0:6]), 'RAW_LOW': _gab_stat(b['RAW_LOW'], a['RAW_LOW']),
             'frame9_HIGH': _gab_stat(b['frame9'][6:9], a['frame9'][6:9])}
        for nm in sorted(set(a) & set(b)):
            if nm not in ('frame9', 'RAW_LOW'):
                r[nm] = _gab_stat(b[nm], a[nm])
        indep += [r['frame9_E1_E2']['bitwise'], r['RAW_LOW']['bitwise']]
        for nm, st in r.items():
            if nm not in ('frame9_E1_E2', 'RAW_LOW'):
                dep[nm] = max(dep.get(nm, 0.0), st['rel_l1'])
        items[f'{key[0]}|spp{key[1]}|r{key[2]}'] = r
    gA = {g['name'] + '|' + g['view']: g for g in mA['guides']}
    g2 = {g['name'] + '|' + g['view']: g for g in m2['guides']}
    guides = {}
    for key in sorted(set(gA) & set(g2)):
        a = _gab_load(root / 'A', gA[key]); b = _gab_load(root / 'A2', g2[key])
        r = {nm: (_gab_keys_cmp(a[nm], b[nm]) if nm == 'keys' else _gab_stat(b[nm], a[nm])) for nm in sorted(set(a) & set(b))}
        nonkey = all(v['bitwise'] for k, v in r.items() if k != 'keys')
        guides[key] = {'all_non_key_bitwise': nonkey, 'keys_bijective': r['keys']['bijective_relabel'],
                       'differing': {k: v['rel_l1'] for k, v in r.items() if k != 'keys' and not v['bitwise']}}
        if key.split('|')[0][0] in ('U', 'G'):
            indep.append(bool(nonkey and r['keys']['bijective_relabel']))
    out['items'] = items
    out['guides'] = guides
    out['table_dependent_max_rel_l1'] = dep
    out['n_table_independent_checks'] = len(indep)
    out['table_independent_bitwise'] = bool(indep) and all(indep)
    out['label'] = ('historical group reproducibility floor across processes; table-dependent differences come from the historical '
                    'table production, which group B does not repeat (B consumes the group A table)')
    return out


def gab_compare(root, prune=False):
    """Third step (numpy only): A vs B (primary RAW / U / G / T; D research control separately), A vs A2 (cross-process
    reproducibility of the historical group), comparator negative controls, process isolation. -> record (groupAB_compare.json)."""
    root = Path(root)
    t0 = time.perf_counter()
    out = {'schema': GAB_SCHEMA + '-compare', 'date': time.strftime('%Y-%m-%d %H:%M:%S'), 'pid': os.getpid(),
           'label': 'separate-process evidence: group A, A2 and B each ran alone in their own process; this comparison imports numpy only'}
    out['A_vs_B'] = gab_compare_pair(root, 'A', 'B')
    have_A2 = (root / 'A2' / 'manifest.json').exists()
    out['A_vs_A2_control'] = gab_control_A2(root) if have_A2 else {'status': 'not run'}
    out['comparator_negative_controls'] = gab_negative_controls(root, 'A')
    out['comparator_negative_controls_aggregation'] = gab_negative_controls_pair(root, 'A')
    mA = json.loads((root / 'A' / 'manifest.json').read_text(encoding='utf-8'))
    mB = json.loads((root / 'B' / 'manifest.json').read_text(encoding='utf-8'))
    wl132_mods = lambda m_: sorted(n for n, f in m_['modules_ecro'].items() if 'ecro_int132' in f and n not in ('__main__', '__mp_main__'))  # noqa: E731
    iso = {'A_no_ecro_int132_module': wl132_mods(mA) == [] and not mA.get('lr3_132_imported') and not mA.get('xri_heavy_initialised'),
           'A_ecro_int132_modules': wl132_mods(mA), 'B_ecro_int132_modules': wl132_mods(mB),
           'A_renderer': mA['renderer']['class'],
           'B_renderer': mB['renderer']['class'], 'pids_distinct': len({mA['pid'], mB['pid']}) == 2,
           'B_bindings_same_snapshot': all(v.get('status') == 'same_snapshot' for v in mB['bindings'].values()),
           'torch_flags_equal': {k: v for k, v in mA['torch_flags'].items() if k != 'memory_cap_gib'} ==
                                {k: v for k, v in mB['torch_flags'].items() if k != 'memory_cap_gib'},
           'B_launch_paths': sorted({it.get('B_launch_path') for it in mB['items']}, key=str),
           'versions_A': mA['versions'], 'versions_B': mB['versions'],
           'plumbing': {'B_rtlr3_runtime_open_attempts': mB.get('rtlr3_runtime_open_attempts'),
                        'B_native_table_kind': mB['transport_binding']['kind'],
                        'B_table_sha_equals_A': mB['native_table_install']['groupA_record']['array_sha256'] == mA['native_table']['array_sha256'],
                        'label': ('PLUMBING (cannot fail when B finishes): the open guard raises inside B (installed after _init_heavy) and '
                                  'set_native_from_groupA_record raises on any sha256 / kind mismatch; recorded as preconditions, not evidence')}}
    if have_A2:
        mA2 = json.loads((root / 'A2' / 'manifest.json').read_text(encoding='utf-8'))
        iso['pids_distinct'] = len({mA['pid'], mB['pid'], mA2['pid']}) == 3
        iso['A2_no_ecro_int132_module'] = wl132_mods(mA2) == [] and not mA2.get('lr3_132_imported') and not mA2.get('xri_heavy_initialised')
    pl_ = iso['plumbing']
    iso['ok'] = bool(iso['A_no_ecro_int132_module'] and pl_['B_rtlr3_runtime_open_attempts'] == 0 and iso['pids_distinct']
                     and pl_['B_native_table_kind'] == 'native' and iso['B_bindings_same_snapshot'] and pl_['B_table_sha_equals_A']
                     and iso['torch_flags_equal'] and iso.get('A2_no_ecro_int132_module', True))
    iso['note'] = ('__main__ / __mp_main__ (this script as the child entry point; in A only its stdlib / numpy section runs: '
                   'lr3_132_imported and xri_heavy_initialised are recorded False) are not counted as ecro_int132 modules')
    out['process_isolation'] = iso
    out['self_consistency_RAW_public_eq_frame9'] = {g: all(it['self_consistency_RAW_public_eq_frame9_sums'] for it in m_['items'])
                                                    for g, m_ in (('A', mA), ('B', mB))}
    out['B_EMIT_info'] = {'items_with_EMIT': sum(1 for it in mB['items'] if 'EMIT_sha256' in it),
                          'note': 'EMIT is a WL132 addition (group B only, not compared; added after reconstruction)'}
    ab = out['A_vs_B']
    out['pass_primary_RAW_U_G_T'] = ab['pass_primary_RAW_U_G_T']
    out['pass_research_D'] = ab['pass_research_D']
    out['pass_A_vs_A2_control_table_independent_bitwise'] = out['A_vs_A2_control']['table_independent_bitwise'] if have_A2 else None
    out['pass_comparator_negative_controls'] = bool(out['comparator_negative_controls']['ok']
                                                    and out['comparator_negative_controls_aggregation']['ok'])
    out['nongating_A2_native_table_within_wl117_tolerance'] = (out['A_vs_A2_control']['native_table']['within_wl117_tolerance']
                                                               if have_A2 else None)
    out['nongating_A2_native_table_rel_l1'] = out['A_vs_A2_control']['native_table']['rel_l1'] if have_A2 else None
    out['nongating_label'] = ('NON-GATING: cross-process variation of the HISTORICAL native table (A vs A2; WL117 table tolerance '
                              '1.3e-7 rel L1). B consumes the group A table (sha256-verified), so this characterises the historical '
                              'table production, not the integration')
    out['scope'] = ('integration equivalence: A and B share historical statement code by design (B imports rtlr3_r117 guide_lanes / '
                    'guide_post; lr3_132 imports rt117_lr3), so A / B bitwise shows that the integrated path reproduces the historical '
                    'outputs, partly over shared statements; it is not a code-independent reimplementation check')
    out['criteria_history'] = GAB_CRITERIA_HISTORY
    out['pass_process_isolation'] = iso['ok']
    out['pass'] = bool(out['pass_primary_RAW_U_G_T'] and out['pass_research_D'] and out['pass_comparator_negative_controls']
                       and out['pass_process_isolation'] and out['pass_A_vs_A2_control_table_independent_bitwise'] is not False
                       and all(out['self_consistency_RAW_public_eq_frame9'].values()))
    out['seconds'] = time.perf_counter() - t0
    if prune and out['pass']:
        n = 0
        for g in ('A', 'A2', 'B'):
            mf = root / g / 'manifest.json'
            if not mf.exists():
                continue
            mm = json.loads(mf.read_text(encoding='utf-8'))
            for it in mm['items'] + mm['guides']:
                p = root / g / it['file']
                if p.exists():
                    p.unlink(); n += 1
        out['pruned_array_files'] = n
        out['pruned_note'] = 'item and guide array files deleted after a passing comparison; manifests (per-array sha256) and tables kept'
    dst = root / 'groupAB_compare.json'
    if dst.exists():                                  # never overwrite an earlier comparison record: timestamped copy
        dst = root / f"groupAB_compare_{time.strftime('%Y%m%d_%H%M%S')}.json"
        k_ = 1
        while dst.exists():
            dst = root / f"groupAB_compare_{time.strftime('%Y%m%d_%H%M%S')}_{k_}.json"; k_ += 1
    out['written_to'] = dst.name
    dst.write_text(json.dumps(out, indent=1, default=_jd), encoding='utf-8', newline='\n')
    return out


def run_stageB_groupAB(out_dir, cfg=None, mem_gb=4.0, with_A2=True, timeout_s=900, prune=False):
    """Stage B harness driver: steps A, (A2), B as separate child processes of this script, then the numpy-only comparison in this
    driver process (which never imports torch / Mitsuba). -> record; record['pass'] decides the exit code."""
    import subprocess
    root = Path(out_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f'{root} is not empty (the Stage B harness never overwrites outputs)')
    root.mkdir(parents=True, exist_ok=True)
    cfg = dict(GAB_DEFAULT, **(cfg or {}))
    if int(cfg['reps']) < 2:
        raise ValueError('reps >= 2 (the comparator negative control compares replicates 0 and 1)')
    (root / 'config.json').write_text(json.dumps(cfg, indent=1), encoding='utf-8', newline='\n')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    steps = {}
    for g in (('A', 'A2', 'B') if with_A2 else ('A', 'B')):
        t0 = time.perf_counter()
        try:
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--groupAB-child', g, '--out', str(root),
                                '--mem-gb', str(mem_gb)], env=env, timeout=timeout_s)
            code = r.returncode
        except subprocess.TimeoutExpired:
            code = 'timeout'
        steps[g] = {'returncode': code, 'seconds': time.perf_counter() - t0}
        if code != 0:
            break
    rec = {'steps': steps}
    if all(v['returncode'] == 0 for v in steps.values()) and 'B' in steps:
        rec.update(gab_compare(root, prune=prune))
    else:
        rec['error'] = 'a step failed; no comparison'
        rec['pass'] = False
    rec['steps'] = steps
    (root / 'groupAB_result.json').write_text(json.dumps(rec, indent=1, default=_jd), encoding='utf-8', newline='\n')
    return rec


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true', help='driver: three child processes (A,L,U then R then C), merged JSON; exit 1 on failure')
    ap.add_argument('--selftest-child', action='store_true')
    ap.add_argument('--phases', default='A,L,R,U')
    ap.add_argument('--mem-gb', type=float, default=4.0)
    ap.add_argument('--out', default=None, help='selftest JSON (default results/int132/dev/xri_132_selftest.json) or the Stage B output folder')
    ap.add_argument('--d01-bundle', default=str(OUT_DEV / 'd01_guides132' / 'd01_SPH_V0.json'))
    ap.add_argument('--raw-blocks', type=int, default=6)
    ap.add_argument('--raw-overhead', action='store_true', help='full WL118A-method RAW-overhead measurement (not part of the selftest)')
    ap.add_argument('--blocks', type=int, default=120)
    ap.add_argument('--warm', type=int, default=12)
    ap.add_argument('--no-gate', action='store_true', help='skip the exclusivity gate (never a decision run)')
    ap.add_argument('--raw-out', default=str(OUT_DEV / 'xri_132_rawqc_lr3.json'))
    ap.add_argument('--stageB-groupAB', action='store_true', help='Stage B: group A / (A2) / B in separate processes + comparison; exit 1 unless pass')
    ap.add_argument('--groupAB-child', default=None, choices=('A', 'A2', 'B'))
    ap.add_argument('--groupAB-compare', action='store_true', help='re-run the numpy-only comparison on an existing --out folder')
    ap.add_argument('--views', default=','.join(GAB_DEFAULT['views']))
    ap.add_argument('--spp', default=','.join(str(x) for x in GAB_DEFAULT['spp']))
    ap.add_argument('--reps', type=int, default=GAB_DEFAULT['reps'])
    ap.add_argument('--realizations', default=','.join(str(x) for x in GAB_DEFAULT['realizations']))
    ap.add_argument('--no-A2', action='store_true', help='skip the A2 reproducibility control process')
    ap.add_argument('--prune-arrays', action='store_true', help='delete the per-item array files after a PASSING comparison (manifests kept)')
    ap.add_argument('--timeout', type=int, default=900, help='per child process (s); 900 = the 15-minute smoke rule')
    a = ap.parse_args()
    code = 0
    if a.selftest:
        r = run_selftest_driver(Path(a.out or OUT_DEV / 'xri_132_selftest.json'), a.d01_bundle, a.raw_blocks, timeout_s=a.timeout)
        print(json.dumps({'all_checks_pass': r['all_checks_pass'], 'checks': r.get('checks'), 'driver': r['driver'],
                          'parts_missing': r['driver_parts_missing'],
                          'inproc_smoke_checks (non-gating)': r.get('inproc_smoke_checks')}, indent=1, default=_jd))
        code = 0 if r['all_checks_pass'] else 1
    elif a.selftest_child:
        r, part_ok = selftest(Path(a.out or OUT_DEV / 'xri_132_selftest.json'), set(a.phases.split(',')), a.d01_bundle, a.raw_blocks, a.mem_gb)
        print(json.dumps({'part_checks_pass': part_ok, 'checks': r['checks']}, default=_jd)[:3000])
        code = 0 if part_ok else 3
    elif a.raw_overhead:
        r = _init_heavy()['raw_overhead_campaign'](a.raw_out, n_warm=a.warm, n_meas=a.blocks, gate=not a.no_gate)
        print(json.dumps({'valid': r['valid'], 'validity': r['validity'], 'median_ms': r['median_ms'],
                          'ratios': {k: v for k, v in r['ratios'].items()}, 'decision': r['decision_B_over_A0_1p05']}, indent=1, default=_jd))
    elif a.stageB_groupAB or a.groupAB_child or a.groupAB_compare:
        if a.out is None:
            raise SystemExit('--out DIR is required for the Stage B group A / B harness')
        if a.groupAB_child:
            cfg = json.loads((Path(a.out) / 'config.json').read_text(encoding='utf-8'))
            _gab_child(a.groupAB_child, a.out, cfg, a.mem_gb)
        elif a.groupAB_compare:
            r = gab_compare(a.out, prune=a.prune_arrays)
            print(json.dumps({k: v for k, v in r.items() if k.startswith(('pass', 'nongating', 'written_to'))}, indent=1, default=_jd))
            code = 0 if r['pass'] else 1
        else:
            cfg = {'views': a.views.split(','), 'spp': [int(x) for x in a.spp.split(',')], 'reps': a.reps,
                   'realizations': [int(x) for x in a.realizations.split(',')]}
            r = run_stageB_groupAB(a.out, cfg, mem_gb=a.mem_gb, with_A2=not a.no_A2, timeout_s=a.timeout, prune=a.prune_arrays)
            print(json.dumps({'steps': r['steps'], **{k: v for k, v in r.items() if k.startswith(('pass', 'nongating'))}}, indent=1, default=_jd))
            code = 0 if r['pass'] else 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
